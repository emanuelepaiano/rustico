//! `rustico describe`: one image and a prompt through the vision tower and the model (M15). The
//! tower runs on the CPU reference encoder; its embeddings replace the image placeholder tokens
//! of the prompt, with the Qwen3-VL mRoPE positions. Greedy decoding.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rustico_engine::{ModelRunner, scheduler::Forward};
use rustico_model::qwen4exp::Media;
use rustico_tokenizer::{ChatTemplate, Tokenizer};
use rustico_vision::{Preprocessor, VisionConfig, VisionEncoder};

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
    #[command(flatten)]
    gpu: GpuArgs,
}

/// Prompt tokens per forward pass.
const BATCH: usize = 32;

#[cfg(not(feature = "cuda"))]
pub fn run(_: &Args) -> Result<()> {
    bail!("rustico describe needs the CUDA build")
}

#[cfg(feature = "cuda")]
pub fn run(a: &Args) -> Result<()> {
    let t0 = Instant::now();
    // 1. The image through the tower.
    let vf = rustico_gguf::GgufFile::open(&a.mmproj).context("open mmproj")?;
    let vcfg = VisionConfig::from_header(&vf.header)?;
    let img = rustico_vision::decode(&std::fs::read(&a.image).context("read image")?)?;
    let pre = Preprocessor::new(&vcfg).run(&img)?;
    let (gw, gh) = (pre.w / vcfg.align(), pre.h / vcfg.align());
    eprintln!(
        "image {}×{} → {}×{} pixels, {} tokens",
        img.w,
        img.h,
        pre.w,
        pre.h,
        gw * gh
    );
    let enc = VisionEncoder::load(&vf, &vcfg)?;
    let embeds = enc.encode(&pre)?;
    drop(enc);
    eprintln!("encoded in {:.1} s", t0.elapsed().as_secs_f32());

    // 2. The model and the prompt.
    let (m, cfg) = crate::load::open(&a.model, &a.splits)?;
    let (model, _plan) = crate::gpu::load(&a.gpu, &m, &cfg)?;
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

//! `FastCpuBackend` against the f32 reference on a real model: the logits of a short text.
//! `RUSTICO_GOLDEN_GGUF=model.gguf cargo test --release -p rustico-cpu --features golden \
//!  --test golden_fast -- --ignored --nocapture` (a few minutes: the reference is slow).
#![cfg(feature = "golden")]

use std::path::Path;

use rustico_backend::Backend;
use rustico_cpu::reference::ggml_round;
use rustico_cpu::{CpuBackend, FastCpuBackend};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{Logits, Model};
use rustico_tokenizer::Tokenizer;

const TEXT: &str = "A hash map stores pairs of keys and values. The key goes through a hash \
    function, whose result picks";

/// The logits after every token, fed in batches of `batch`.
fn logits<B: Backend>(b: B, m: &GgufModel, tokens: &[u32], batch: usize) -> (Vec<f32>, usize) {
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let model = Model::load(b, m, &cfg).unwrap();
    let nv = model.dims.n_vocab;
    let mut st = model.new_state().unwrap();
    let mut ws = model.workspace(batch).unwrap();
    let mut out = vec![0f32; tokens.len() * nv];
    for (t, o) in tokens.chunks(batch).zip(out.chunks_mut(batch * nv)) {
        model.forward(&mut st, &mut ws, t, Logits::All, o).unwrap();
    }
    (out, nv)
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
    let sum: f64 = x.iter().map(|&v| (v as f64 - max).exp()).sum();
    x.iter().map(|&v| v as f64 - max - sum.ln()).collect()
}

/// Mean and largest KL divergence, and tokens whose most likely successor differs.
fn compare(want: &[f32], got: &[f32], nv: usize) -> (f64, f64, usize) {
    let (mut sum, mut worst, mut flips) = (0.0, 0f64, 0);
    let top = |x: &[f32]| (0..nv).max_by(|&a, &b| x[a].total_cmp(&x[b]));
    for (w, g) in want.chunks(nv).zip(got.chunks(nv)) {
        let (p, q) = (log_softmax(w), log_softmax(g));
        let kl: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        sum += kl;
        worst = worst.max(kl);
        flips += (top(w) != top(g)) as usize;
    }
    (sum / (want.len() / nv) as f64, worst, flips)
}

#[test]
#[ignore = "needs a model file"]
fn logits_match_the_reference() {
    let path = std::env::var("RUSTICO_GOLDEN_GGUF").expect("RUSTICO_GOLDEN_GGUF not set");
    let m = GgufModel::open(Path::new(&path)).unwrap();
    let tokens = Tokenizer::from_gguf(m.header())
        .unwrap()
        .encode(TEXT, true, false);
    // How far rounding the activations takes the reference from itself: the fast backend, which
    // rounds them too, must not be farther.
    let (exact, nv) = logits(CpuBackend::new(), &m, &tokens, 16);
    ggml_round::set_enabled(true);
    let rounded = logits(CpuBackend::new(), &m, &tokens, 16).0;
    ggml_round::set_enabled(false);
    let one = logits(FastCpuBackend::new(None), &m, &tokens, 1).0;
    let many = logits(FastCpuBackend::new(None), &m, &tokens, 16).0;
    let show = |what: &str, a: &[f32], b: &[f32]| {
        let (mean, worst, flips) = compare(a, b, nv);
        eprintln!("{what}: KL mean {mean:.2e}, worst {worst:.2e}, {flips} different top-1");
        mean
    };
    eprintln!("{} tokens", tokens.len());
    let noise = show("reference, rounded", &exact, &rounded);
    let fast = show("fast", &exact, &many);
    show("fast against rounded", &rounded, &many);
    assert!(one == many, "the batch size changes the logits");
    assert!(
        fast < 2.0 * noise + 1e-4,
        "KL {fast:e}, rounding alone {noise:e}"
    );
}

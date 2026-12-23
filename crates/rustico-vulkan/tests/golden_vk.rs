//! The real model truncated to its first `LAYERS` layers (Engram on layer 1, DeltaNet on 0–2,
//! sparse attention on 3) on the Vulkan backend, against the same graph on `CpuBackend`
//! (bit-identical to the M2 reference). Prompt in batches, then greedy decode steps.
//! Needs the model in `$RUSTICO_MODELS` and a Vulkan GPU.
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model, ModelViews};
use rustico_vulkan::VulkanBackend;

const LAYERS: usize = 4;

fn model() -> GgufModel {
    if let Ok(p) = std::env::var("RUSTICO_TEST_MODEL") {
        return GgufModel::open(Path::new(&p)).unwrap();
    }
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

fn truncated<'m>(m: &'m GgufModel, cfg: &ModelConfig) -> ModelViews<'m> {
    let mut v = qwen4exp::load(m, cfg).unwrap();
    v.layers.truncate(LAYERS);
    v.dims.layers.truncate(LAYERS);
    v
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len())
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
        .unwrap()
}

/// Prompt batches then `decode` greedy steps; returns every logit row and the decode tokens.
fn run<B: Backend>(
    g: &Model<'_, B>,
    prompt: &[u32],
    batches: &[usize],
    decode: usize,
) -> Vec<Vec<f32>> {
    let nv = g.dims.n_vocab;
    let mut st = g.new_state().unwrap();
    let mut ws = g.workspace(*batches.iter().max().unwrap()).unwrap();
    let mut rows = Vec::new();
    let mut at = 0;
    for &b in batches {
        let mut out = vec![0.0f32; b * nv];
        g.forward(&mut st, &mut ws, &prompt[at..at + b], Logits::All, &mut out)
            .unwrap();
        rows.extend(out.chunks(nv).map(|r| r.to_vec()));
        at += b;
    }
    assert_eq!(at, prompt.len());
    for _ in 0..decode {
        let next = argmax(rows.last().unwrap()) as u32;
        let mut l = vec![0.0f32; nv];
        g.forward(&mut st, &mut ws, &[next], Logits::Last, &mut l)
            .unwrap();
        rows.push(l);
    }
    rows
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a Vulkan GPU"]
fn truncated_model_on_vulkan_matches_cpu() {
    check(false);
}

/// The same with `top_k` cut to two blocks, so the 48 prompt tokens really are sparse.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a Vulkan GPU"]
fn sparse_selection_on_vulkan_matches_cpu() {
    check(true);
}

fn check(sparse: bool) {
    if rustico_vulkan::enumerate()
        .map(|d| d.is_empty())
        .unwrap_or(true)
    {
        eprintln!("no Vulkan device: skipped");
        return;
    }
    const BASE: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    const DECODE: usize = 4;
    let prompt: Vec<u32> = BASE.iter().cycle().take(48).copied().collect();
    let batches = [3, 3, 2, 40];
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let mut v = truncated(&m, &cfg);
    if sparse {
        for l in &mut v.layers {
            if let rustico_model::qwen4exp::MixerViews::Sparse(d, _) = &mut l.mixer {
                d.top_k = 2 * d.kpool;
                eprintln!("kpool {} top_k {}", d.kpool, d.top_k);
            }
        }
    }

    let t = Instant::now();
    let idx = std::env::var("RUSTICO_VK_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let gpu = Model::new(VulkanBackend::new(idx).unwrap(), &v).unwrap();
    eprintln!("Vulkan load {:.1} s", t.elapsed().as_secs_f64());
    let got = run(&gpu, &prompt, &batches, DECODE);

    let cpu = Model::new(CpuBackend::new(), &v).unwrap();
    let want = run(&cpu, &prompt, &batches, DECODE);

    assert_eq!(got.len(), want.len());
    let mut worst = 0f64;
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0f64, f64::max)
            / scale;
        worst = worst.max(err);
        assert!(a.iter().all(|v| v.is_finite()), "row {i}: non-finite");
        assert_eq!(
            argmax(a),
            argmax(b),
            "row {i}: top-1 differs (err {err:.1e})"
        );
        assert!(err <= 1e-3, "row {i}: {err:.2e}");
    }
    eprintln!(
        "{} logit rows, worst max-abs error / max |logit| = {worst:.1e}",
        got.len()
    );
    rustico_cpu::reference::set_threads(1);
}

/// Verification passes of 8 tokens of which some are kept: the sequence must go on like one that
/// ran only the kept tokens. Prints what a pass and going back cost (`RUSTICO_TEST_LAYERS` layers).
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a Vulkan GPU"]
fn going_back_into_a_verification_pass_matches_a_rerun() {
    const N: usize = 8;
    let index = std::env::var("RUSTICO_VK_DEVICE").map_or(0, |v| v.parse().unwrap());
    let layers = std::env::var("RUSTICO_TEST_LAYERS").map_or(LAYERS, |v| v.parse().unwrap());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let mut v = qwen4exp::load(&m, &cfg).unwrap();
    v.layers.truncate(layers);
    v.dims.layers.truncate(layers);
    let g = Model::new(VulkanBackend::new(index).unwrap(), &v).unwrap();
    let mut ws = g.workspace(64).unwrap();
    let toks: Vec<u32> = (0..512u32).map(|i| 2000 + 41 * i).collect();
    let (mut a, mut b) = (g.new_state().unwrap(), g.new_state().unwrap());
    let mut last = vec![0.0f32; g.dims.n_vocab];
    let mut one = |st: &mut _, ws: &mut _, t: &[u32]| {
        g.forward(st, ws, t, Logits::Last, &mut last).unwrap();
        last.clone()
    };
    one(&mut a, &mut ws, &toks[..50]);
    one(&mut b, &mut ws, &toks[..50]);
    let (mut at, mut verify, mut back) = (50, Vec::new(), Vec::new());
    for round in 0..40 {
        let kept = 1 + round % (N - 1);
        let mut ids = [0.0f32; N];
        let t = Instant::now();
        g.spec_begin(&mut a).unwrap();
        let on = g.spec_capture(&mut a, N, true).unwrap();
        let pass = &toks[at..at + N];
        g.forward(&mut a, &mut ws, pass, Logits::Argmax, &mut ids)
            .unwrap();
        if on {
            g.spec_capture(&mut a, N, false).unwrap();
        }
        verify.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        if !g.spec_restore(&mut a, kept - 1).unwrap() {
            g.spec_rollback(&mut a).unwrap();
            one(&mut a, &mut ws, &toks[at..at + kept]);
        }
        g.backend().synchronize().unwrap();
        back.push(t.elapsed().as_secs_f64() * 1e3);
        one(&mut b, &mut ws, &toks[at..at + kept]);
        at += kept;
        let (x, y) = (
            one(&mut a, &mut ws, &toks[at..=at]),
            one(&mut b, &mut ws, &toks[at..=at]),
        );
        at += 1;
        let scale = y.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = x
            .iter()
            .zip(&y)
            .fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(worst <= 1e-3 * scale, "round {round}: {worst} of {scale}");
    }
    verify[1..].sort_by(f64::total_cmp);
    back[1..].sort_by(f64::total_cmp);
    eprintln!(
        "{layers} layers: verify {N} tokens {:.2} ms, go back {:.2} ms (medians)",
        verify[20], back[20]
    );
}

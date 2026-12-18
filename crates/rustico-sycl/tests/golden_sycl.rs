//! The real model truncated to its first `LAYERS` layers (Engram on layer 1, DeltaNet on 0–2,
//! sparse attention on 3) on the SYCL backend, against the same graph on `CpuBackend`
//! (bit-identical to the M2 reference). Prompt in batches, then greedy decode steps.
//! Needs the model in `$RUSTICO_MODELS` and a SYCL device (or the host stub).
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model, ModelViews};
use rustico_sycl::SyclBackend;

const LAYERS: usize = 4;

fn layers() -> usize {
    std::env::var("RUSTICO_GOLDEN_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(LAYERS)
}

/// The tests share the process-wide CPU thread count and one GPU: run them one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model() -> GgufModel {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

fn truncated<'m>(m: &'m GgufModel, cfg: &ModelConfig) -> ModelViews<'m> {
    let mut v = qwen4exp::load(m, cfg).unwrap();
    v.layers.truncate(layers());
    v.dims.layers.truncate(layers());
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
#[ignore = "needs the model in $RUSTICO_MODELS and a SYCL device (or the host stub)"]
fn truncated_model_on_sycl_matches_cpu() {
    check(false);
}

/// The same with `top_k` cut to two blocks, so the 48 prompt tokens really are sparse.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a SYCL device (or the host stub)"]
fn sparse_selection_on_sycl_matches_cpu() {
    check(true);
}

fn check(sparse: bool) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if rustico_sycl::devices().is_empty() {
        eprintln!("no SYCL device: skipped");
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
    let idx = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let gpu = Model::new(SyclBackend::new(idx).unwrap(), &v).unwrap();
    eprintln!("SYCL load {:.1} s", t.elapsed().as_secs_f64());
    // First the exact float products, held to 1e-3; the default integer-dot matvec is below.
    gpu.backend().device().set_integer_matvec(false);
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

    // The default decode path: integer dot products on q8_1 activations (ggml's mmvq, as on
    // CUDA) for the Q6_K matrices. Only the prompt rows: decode feeds back each run's own token.
    gpu.backend().device().set_integer_matvec(true);
    let got = run(&gpu, &prompt, &batches, DECODE);
    let (mut worst, mut same) = (0f64, 0);
    for (a, b) in got.iter().zip(&want).take(prompt.len()) {
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0f64, f64::max)
            / scale;
        assert!(a.iter().all(|v| v.is_finite()), "q8_1 matvec: non-finite");
        worst = worst.max(err);
        same += (argmax(a) == argmax(b)) as usize;
    }
    eprintln!(
        "q8_1 matvec: {} prompt rows, worst {worst:.1e}, same top-1 in {same}",
        prompt.len()
    );
    // The same criteria as the CUDA golden test (golden_gpu.rs): max-abs over the logits of a
    // truncated model is harsh on activation rounding; the full model (perplexity, speculative
    // identity) is the accuracy check. Here: no gross error, same top-1 in most rows. Since the
    // integer matvec runs up to 191 rows (F1, 2026-12-17) all 48 prompt rows take it (before, the
    // 40-row batch took the float GEMM): the full model agrees with the float products on 94% of
    // top-1 (integer_matvec_keeps_the_perplexity), so 48 rows give ~45 ± 1.6; measured 45 (dense)
    // and 42 (sparse). The bar was 90%, met then by the float rows; it is 85% for 48 integer rows.
    assert!(worst < 0.5, "q8_1 matvec: {worst:.1e}");
    assert!(
        same * 100 >= prompt.len() * 85,
        "q8_1 matvec: same top-1 in {same}"
    );
    rustico_cpu::reference::set_threads(1);
}

/// Two runs of the same forced token sequence (no CPU reference) must give identical logits.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a SYCL device"]
fn sycl_is_deterministic() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    let g = Model::new(SyclBackend::new(0).unwrap(), &v).unwrap();
    let nv = g.dims.n_vocab;
    let toks: Vec<u32> = (0..40u32).map(|i| 1000 + 37 * i).collect();
    let go = || {
        let mut st = g.new_state().unwrap();
        let mut ws = g.workspace(16).unwrap();
        let mut rows = Vec::new();
        let mut out = vec![0.0f32; nv];
        g.forward(&mut st, &mut ws, &toks[..9], Logits::Last, &mut out)
            .unwrap();
        rows.push(out.clone());
        for t in &toks[9..] {
            g.forward(&mut st, &mut ws, &[*t], Logits::Last, &mut out)
                .unwrap();
            rows.push(out.clone());
        }
        rows
    };
    let (a, b) = (go(), go());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let d = x
            .iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max);
        eprintln!("step {i}: max diff {d:e}");
    }
    assert!(a == b, "runs differ");
}

/// A verification pass whose first tokens are kept: going back to the state after them with the
/// per-token snapshots must continue exactly like running only those tokens (the pass crosses
/// an attention block boundary on the way).
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a SYCL device"]
fn snapshot_restore_matches_a_rerun() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    let g = Model::new(SyclBackend::new(0).unwrap(), &v).unwrap();
    let nv = g.dims.n_vocab;
    let toks: Vec<u32> = (0..32u32).map(|i| 2000 + 41 * i).collect();
    let mut ws = g.workspace(16).unwrap();
    for prefix in [9usize, 10, 11, 12] {
        for (n, m_kept) in [(4usize, 0usize), (4, 1), (4, 2), (5, 3)] {
            let next = toks[30];
            // A: verify n tokens, keep m_kept + 1, restore, continue.
            let mut sa = g.new_state().unwrap();
            let mut out = vec![0.0f32; nv];
            g.forward(&mut sa, &mut ws, &toks[..prefix], Logits::Last, &mut out)
                .unwrap();
            g.spec_begin(&mut sa).unwrap();
            assert!(g.spec_capture(&mut sa, n, true).unwrap());
            let mut all = vec![0.0f32; n * nv];
            g.forward(
                &mut sa,
                &mut ws,
                &toks[prefix..prefix + n],
                Logits::All,
                &mut all,
            )
            .unwrap();
            g.spec_capture(&mut sa, n, false).unwrap();
            assert!(g.spec_restore(&mut sa, m_kept).unwrap());
            assert_eq!(sa.pos, prefix + m_kept + 1);
            let mut a = vec![0.0f32; nv];
            g.forward(&mut sa, &mut ws, &[next], Logits::Last, &mut a)
                .unwrap();
            // B: only the kept tokens, then the same continuation.
            let mut sb = g.new_state().unwrap();
            g.forward(&mut sb, &mut ws, &toks[..prefix], Logits::Last, &mut out)
                .unwrap();
            g.forward(
                &mut sb,
                &mut ws,
                &toks[prefix..prefix + m_kept + 1],
                Logits::Last,
                &mut out,
            )
            .unwrap();
            let mut b = vec![0.0f32; nv];
            g.forward(&mut sb, &mut ws, &[next], Logits::Last, &mut b)
                .unwrap();
            let d = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max);
            eprintln!("prefix {prefix} n {n} kept {}: max diff {d:e}", m_kept + 1);
            assert!(d < 1e-3, "restored state differs by {d}");
        }
    }
}

/// The whole model on the device, wikitext-2 scored as `rustico perplexity` does (chunks of 512, the
/// second half scored) but fed in batches of 8 tokens, so every product goes through the matvec:
/// the integer-dot matvec (q8_1 activations) against the float products. Prints both perplexities,
/// the top-1 agreement and the mean KL between the two; fails if the perplexity moves by more than
/// 1% or the top-1 agrees in less than 90% of the scored tokens. For scale: on CUDA, rustico and
/// llama.cpp (two correct implementations) agree on the top-1 in ~94.5% of the tokens (golden_full).
/// Measured 2026-12-17 (4 chunks): Q6_K alone 95.7%, KL 1.5e-2; Q6_K + Q8_0 94.4%, KL 2.2e-2;
/// perplexity −0.7% and −0.5%.
/// `RUSTICO_WIKITEXT` points to `wiki.test.raw` (default `~/.cache/rustico/data/wikitext-2-raw/`),
/// `RUSTICO_PPL_CHUNKS` sets the chunk count (default 4).
#[test]
#[ignore = "needs the whole model in $RUSTICO_MODELS, wikitext-2 and a SYCL device with ~16 GB"]
fn integer_matvec_keeps_the_perplexity() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if rustico_sycl::devices().is_empty() || rustico_sycl::is_stub() {
        eprintln!("no SYCL device: skipped");
        return;
    }
    let path = std::env::var("RUSTICO_WIKITEXT").unwrap_or_else(|_| {
        format!(
            "{}/.cache/rustico/data/wikitext-2-raw/wiki.test.raw",
            std::env::var("HOME").unwrap()
        )
    });
    let chunks: usize = std::env::var("RUSTICO_PPL_CHUNKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    const CTX: usize = 512;
    const BATCH: usize = 8;
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let tok = rustico_tokenizer::Tokenizer::from_gguf(m.header()).unwrap();
    let text = std::fs::read_to_string(&path).expect("wikitext");
    let ids = tok.encode(&text[..text.len().min(400_000)], true, false);
    assert!(ids.len() >= chunks * CTX, "text too short");
    let v = qwen4exp::load(&m, &cfg).unwrap();
    let g = Model::new(SyclBackend::new(0).unwrap(), &v).unwrap();
    let nv = g.dims.n_vocab;

    // per scored token: log-softmax rows of each mode
    let score = |integer: bool| -> Vec<Vec<f32>> {
        g.backend().device().set_integer_matvec(integer);
        let mut rows = Vec::new();
        for c in 0..chunks {
            let toks = &ids[c * CTX..(c + 1) * CTX];
            let mut st = g.new_state().unwrap();
            let mut ws = g.workspace(BATCH).unwrap();
            let mut out = vec![0.0f32; BATCH * nv];
            for (b, part) in toks.chunks(BATCH).enumerate() {
                g.forward(
                    &mut st,
                    &mut ws,
                    part,
                    Logits::All,
                    &mut out[..part.len() * nv],
                )
                .unwrap();
                for i in 0..part.len() {
                    let at = b * BATCH + i; // position of the token whose logits these are
                    if at >= CTX / 2 && at + 1 < CTX {
                        let l = &out[i * nv..(i + 1) * nv];
                        let mx = l.iter().fold(f32::MIN, |a, &x| a.max(x));
                        let lse = mx + l.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
                        rows.push(l.iter().map(|&x| x - lse).collect());
                    }
                }
            }
        }
        rows
    };
    let t = Instant::now();
    let float = score(false);
    let int = score(true);
    eprintln!(
        "scored {} tokens twice in {:.0} s",
        float.len(),
        t.elapsed().as_secs_f64()
    );
    g.backend().device().set_integer_matvec(true);

    let mut targets = Vec::new();
    for c in 0..chunks {
        for at in CTX / 2..CTX - 1 {
            targets.push(ids[c * CTX + at + 1] as usize);
        }
    }
    assert_eq!(targets.len(), float.len());
    let (mut nll_f, mut nll_i, mut kl, mut same) = (0f64, 0f64, 0f64, 0usize);
    for ((f, i), &y) in float.iter().zip(&int).zip(&targets) {
        nll_f -= f[y] as f64;
        nll_i -= i[y] as f64;
        kl += f
            .iter()
            .zip(i)
            .map(|(&a, &b)| (a as f64).exp() * (a as f64 - b as f64))
            .sum::<f64>();
        same += (argmax(f) == argmax(i)) as usize;
    }
    let n = targets.len() as f64;
    let (ppl_f, ppl_i) = ((nll_f / n).exp(), (nll_i / n).exp());
    eprintln!(
        "perplexity float {ppl_f:.4}, integer {ppl_i:.4} ({:+.2}%); same top-1 {:.1}%; mean KL {:.2e}",
        (ppl_i / ppl_f - 1.0) * 100.0,
        same as f64 / n * 100.0,
        kl / n
    );
    assert!((ppl_i / ppl_f - 1.0).abs() < 0.01);
    assert!(same as f64 >= 0.90 * n);
}

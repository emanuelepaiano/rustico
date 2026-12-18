//! Several sequences in one forward pass ([`Model::forward_multi`]) against each sequence run
//! alone, on the full model and the SYCL device, bit for bit: short prompts of different lengths
//! prefilled together and decoded together, a prefill chunk mixed with a decode token, and four
//! copies of one longer prompt (more than 16 rows: the tiled GEMM) prefilled and decoded together,
//! as `rustico serve --parallel 4` does with identical requests. Needs `$RUSTICO_MODELS`
//! (Qwen4-35B-A3B IQ3_XXS) and a SYCL device (`RUSTICO_SYCL_DEVICE`, default 0).
#![cfg(feature = "golden")]

use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{Logits, Model, State, Workspace};
use rustico_sycl::SyclBackend;

type M<'a> = Model<'a, SyclBackend>;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The largest |Δ logit| of each sequence of a batch against its lone run (printed).
fn diffs(what: &str, multi: &[f32], alone: &[Vec<f32>], v: usize) -> Vec<f32> {
    let d: Vec<f32> = alone
        .iter()
        .enumerate()
        .map(|(i, a)| max_diff(&multi[i * v..(i + 1) * v], a))
        .collect();
    eprintln!("{what}: max |Δ logit| per sequence {d:?}");
    d
}

/// Each prompt alone, then `steps` greedy tokens: the logits after the prompt and each step.
fn lone(model: &M<'_>, ws: &mut Workspace<SyclBackend>, p: &[u32], steps: usize) -> Vec<Vec<f32>> {
    let v = model.dims.n_vocab;
    let mut st = model.new_state().unwrap();
    let mut l = vec![0.0; v];
    model.forward(&mut st, ws, p, Logits::Last, &mut l).unwrap();
    let mut out = vec![l.clone()];
    for _ in 0..steps {
        let t = argmax(&l);
        model
            .forward(&mut st, ws, &[t], Logits::Last, &mut l)
            .unwrap();
        out.push(l.clone());
    }
    out
}

/// The prompts in one pass, then `steps` decode passes of all of them (each fed its lone greedy
/// token, so the runs stay aligned); every stage's differences.
fn together(
    model: &M<'_>,
    ws: &mut Workspace<SyclBackend>,
    prompts: &[Vec<u32>],
    alone: &[Vec<Vec<f32>>],
    steps: usize,
    label: &str,
) -> Vec<f32> {
    let v = model.dims.n_vocab;
    let k = prompts.len();
    let mut sts: Vec<State<SyclBackend>> = (0..k).map(|_| model.new_state().unwrap()).collect();
    let mut out = vec![0.0; k * v];
    let col = |step: usize| -> Vec<Vec<f32>> { alone.iter().map(|s| s[step].clone()).collect() };
    let mut all = Vec::new();
    {
        let mut seqs: Vec<(&mut State<SyclBackend>, &[u32])> = sts
            .iter_mut()
            .zip(prompts)
            .map(|(s, p)| (s, p.as_slice()))
            .collect();
        model.forward_multi(&mut seqs, ws, &mut out).unwrap();
    }
    all.extend(diffs(&format!("{label} prefill"), &out, &col(0), v));
    for step in 1..=steps {
        let toks: Vec<[u32; 1]> = alone.iter().map(|s| [argmax(&s[step - 1])]).collect();
        let mut seqs: Vec<(&mut State<SyclBackend>, &[u32])> = sts
            .iter_mut()
            .zip(&toks)
            .map(|(s, t)| (s, t.as_slice()))
            .collect();
        model.forward_multi(&mut seqs, ws, &mut out).unwrap();
        all.extend(diffs(
            &format!("{label} decode {step}"),
            &out,
            &col(step),
            v,
        ));
    }
    all
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a SYCL device"]
fn forward_multi_matches_single() {
    if rustico_sycl::devices().is_empty() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let model = Model::load(SyclBackend::new(dev).unwrap(), &m, &cfg).unwrap();
    let mut ws = model.workspace(256).unwrap();
    let mut worst = Vec::new();

    // Short prompts of different lengths (at most 15 rows together: the matvec path).
    let short: Vec<Vec<u32>> = [(1000u32, 6usize), (5000, 4), (20000, 5)]
        .iter()
        .map(|&(b, n)| (0..n as u32).map(|i| b + 7 * i).collect())
        .collect();
    let alone: Vec<_> = short.iter().map(|p| lone(&model, &mut ws, p, 4)).collect();
    worst.extend(together(&model, &mut ws, &short, &alone, 4, "short"));

    // Four copies of a 40-token prompt: 160 prefill rows together (the GEMM path), 4-row decodes.
    let long: Vec<u32> = (0..40u32).map(|i| 3000 + 13 * i).collect();
    let one = lone(&model, &mut ws, &long, 6);
    let copies = vec![long.clone(); 4];
    let alone4 = vec![one; 4];
    worst.extend(together(&model, &mut ws, &copies, &alone4, 6, "4 copies"));

    // A decode token of one sequence in the same pass as another's prompt, as the server mixes a
    // running request with one that just arrived: short (≤ 15 rows) and long (≥ 16 rows) prompts.
    for plen in [8usize, 40] {
        let p: Vec<u32> = (0..plen as u32).map(|i| 30000 + 11 * i).collect();
        let first = &short[0];
        let t0 = argmax(&alone[0][0]);
        let mut st0 = model.new_state().unwrap();
        model
            .forward(&mut st0, &mut ws, first, Logits::None, &mut [])
            .unwrap();
        let mut s1 = model.new_state().unwrap();
        let mut out2 = vec![0.0; 2 * model.dims.n_vocab];
        {
            let t = [t0];
            let mut seqs: Vec<(&mut State<SyclBackend>, &[u32])> =
                vec![(&mut st0, &t[..]), (&mut s1, p.as_slice())];
            model.forward_multi(&mut seqs, &mut ws, &mut out2).unwrap();
        }
        let lone_p = lone(&model, &mut ws, &p, 0).remove(0);
        let want = [alone[0][1].clone(), lone_p];
        worst.extend(diffs(
            &format!("mixed decode + {plen}-token prompt"),
            &out2,
            &want,
            model.dims.n_vocab,
        ));
    }

    // Three 8-token blocks after the short prompts (24 rows, each sequence short): like three
    // users verifying a draft each in one pass.
    let v = model.dims.n_vocab;
    let blocks: Vec<Vec<u32>> = (0..3u32)
        .map(|s| (0..8u32).map(|i| 40000 + 100 * s + 3 * i).collect())
        .collect();
    let mut want = Vec::new();
    let mut sts: Vec<State<SyclBackend>> = Vec::new();
    for (p, blk) in short.iter().zip(&blocks) {
        let mut st = model.new_state().unwrap();
        model
            .forward(&mut st, &mut ws, p, Logits::None, &mut [])
            .unwrap();
        let mut lone_st = model.new_state().unwrap();
        model
            .forward(&mut lone_st, &mut ws, p, Logits::None, &mut [])
            .unwrap();
        let mut l = vec![0.0; v];
        model
            .forward(&mut lone_st, &mut ws, blk, Logits::Last, &mut l)
            .unwrap();
        want.push(l);
        sts.push(st);
    }
    let mut out3 = vec![0.0; 3 * v];
    {
        let mut seqs: Vec<(&mut State<SyclBackend>, &[u32])> = sts
            .iter_mut()
            .zip(&blocks)
            .map(|(s, b)| (s, b.as_slice()))
            .collect();
        model.forward_multi(&mut seqs, &mut ws, &mut out3).unwrap();
    }
    worst.extend(diffs("3 blocks of 8 tokens", &out3, &want, v));

    let bad = worst.iter().filter(|&&d| d != 0.0).count();
    assert_eq!(bad, 0, "{bad} batched rows differ from their lone run");
}

//! Several sequences in one forward pass ([`Model::forward_multi`]) against each sequence run
//! alone, on the full model, bit for bit: on the GPU (f32 products) prompts of different lengths
//! prefilled together, then greedy decode steps of all of them in one pass, then a prefill
//! chunk mixed with a decode token; on the CPU two sequences in either order and twice the
//! same. Needs `$RUSTICO_MODELS` (Qwen4-35B-A3B IQ3_XXS).
#![cfg(feature = "golden")]

use rustico_cuda::{CudaBackend, CudaOptions, Device, ExpertPlacement};
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model, State, Workspace};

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

/// Each sequence of a batch gets exactly the logits of its lone run.
fn check(what: &str, multi: &[f32], alone: &[Vec<f32>], v: usize) {
    for (i, a) in alone.iter().enumerate() {
        let d = max_diff(&multi[i * v..(i + 1) * v], a);
        assert_eq!(d, 0.0, "{what} seq {i}: max |Δ logit| {d}");
    }
    eprintln!("{what}: {} sequences exact", alone.len());
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS"]
fn forward_multi_matches_single() {
    if Device::count() == 0 {
        return;
    }
    for exact in [true, false] {
        eprintln!("exact matvec: {exact}");
        multi_case(exact);
    }
}

fn multi_case(exact: bool) {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = qwen4exp::Dims::from_config(&cfg);
    let kv = GgmlType::Q8_0;
    let mut po = rustico_moe::PlanOptions::new(5_800 << 20, 4096);
    (po.cache_k, po.cache_v) = (kv, kv);
    let mut o = CudaOptions::new((po.vram_budget - po.reserve) as usize);
    // Every expert on the CPU at every batch size (no VRAM cache, whose contents would change
    // between the runs): the same arithmetic alone and together, row by row.
    o.experts = ExpertPlacement::Hybrid { slots_per_layer: 0 };
    o.cpu_threads = 7;
    (o.cache_k, o.cache_v, o.max_ctx) = (kv, kv, po.ctx);
    o.prefill_gpu_min_tokens = usize::MAX;
    // Up to 16 rows the products are row by row whatever the batch: the f32 matvec, and the q8_1
    // integer kernel (mmvq), whose split of K is the same at every number of columns.
    o.exact_matvec = exact;
    let model = Model::load(CudaBackend::with_options(0, o).unwrap(), &m, &cfg).unwrap();
    let v = d.n_vocab;

    // Three prompts (token ids of ordinary text ranges).
    // At most 16 rows in a pass: the products stay on the row-by-row f32 path (from 17 rows
    // cuBLAS SGEMM, whose algorithm, and rounding, depends on the shape).
    let lens = [6usize, 4, 5];
    let prompts: Vec<Vec<u32>> = [(1000u32, lens[0]), (5000, lens[1]), (20000, lens[2])]
        .iter()
        .map(|&(b, n)| (0..n as u32).map(|i| b + 7 * i).collect())
        .collect();
    let mut ws: Workspace<CudaBackend> = model.workspace(128).unwrap();

    // Alone: each prompt, then 4 greedy steps.
    let mut alone: Vec<Vec<Vec<f32>>> = Vec::new(); // [seq][step] logits
    for p in &prompts {
        let mut st = model.new_state().unwrap();
        let mut steps = Vec::new();
        let mut l = vec![0.0; v];
        model
            .forward(&mut st, &mut ws, p, Logits::Last, &mut l)
            .unwrap();
        steps.push(l.clone());
        for _ in 0..4 {
            let t = argmax(&l);
            model
                .forward(&mut st, &mut ws, &[t], Logits::Last, &mut l)
                .unwrap();
            steps.push(l.clone());
        }
        alone.push(steps);
    }

    // Together: the three prompts in one pass, then the decode steps in one pass each.
    let mut sts: Vec<State<CudaBackend>> = (0..3).map(|_| model.new_state().unwrap()).collect();
    let mut out = vec![0.0; 3 * v];
    {
        let mut seqs: Vec<(&mut State<CudaBackend>, &[u32])> = sts
            .iter_mut()
            .zip(&prompts)
            .map(|(s, p)| (s, p.as_slice()))
            .collect();
        model.forward_multi(&mut seqs, &mut ws, &mut out).unwrap();
    }
    let col = |step: usize| -> Vec<Vec<f32>> { alone.iter().map(|s| s[step].clone()).collect() };
    check("prefill", &out, &col(0), v);
    for step in 1..=4 {
        // Feed each sequence its own lone greedy token, so the comparison stays aligned.
        let toks: Vec<[u32; 1]> = alone.iter().map(|s| [argmax(&s[step - 1])]).collect();
        let mut seqs: Vec<(&mut State<CudaBackend>, &[u32])> = sts
            .iter_mut()
            .zip(&toks)
            .map(|(s, t)| (s, t.as_slice()))
            .collect();
        model.forward_multi(&mut seqs, &mut ws, &mut out).unwrap();
        check(&format!("decode {step}"), &out, &col(step), v);
    }

    // A prefill chunk mixed with decode tokens: a new sequence's 12 tokens with one decode token
    // of sequence 0, against both alone.
    let p4: Vec<u32> = (0..12u32).map(|i| 30000 + 11 * i).collect();
    let t0 = argmax(&alone[0][4]);
    let mut st0 = model.new_state().unwrap();
    let mut l = vec![0.0; v];
    let mut lone0 = Vec::new();
    model
        .forward(&mut st0, &mut ws, &prompts[0], Logits::None, &mut [])
        .unwrap();
    for s in 1..=4 {
        let t = argmax(&alone[0][s - 1]);
        model
            .forward(&mut st0, &mut ws, &[t], Logits::None, &mut [])
            .unwrap();
    }
    model
        .forward(&mut st0, &mut ws, &[t0], Logits::Last, &mut l)
        .unwrap();
    lone0.push(l.clone());
    let mut st4 = model.new_state().unwrap();
    model
        .forward(&mut st4, &mut ws, &p4, Logits::Last, &mut l)
        .unwrap();
    lone0.push(l.clone());
    let mut s4 = model.new_state().unwrap();
    let mut out2 = vec![0.0; 2 * v];
    {
        let t0a = [t0];
        let mut seqs: Vec<(&mut State<CudaBackend>, &[u32])> =
            vec![(&mut sts[0], &t0a[..]), (&mut s4, p4.as_slice())];
        model.forward_multi(&mut seqs, &mut ws, &mut out2).unwrap();
    }
    check("mixed", &out2, &lone0, v);
}

/// The same on the CPU backend (its kernels are row by row at every batch size): two sequences
/// in one pass give exactly the logits of each alone.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS"]
fn forward_multi_matches_single_cpu() {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let model = Model::load(rustico_cpu::CpuBackend::new(), &m, &cfg).unwrap();
    let v = model.dims.n_vocab;
    let prompts: [Vec<u32>; 2] = [
        (0..6u32).map(|i| 1000 + 7 * i).collect(),
        (0..4u32).map(|i| 5000 + 7 * i).collect(),
    ];
    let mut ws = model.workspace(32).unwrap();
    let alone: Vec<Vec<f32>> = prompts
        .iter()
        .map(|p| {
            let mut st = model.new_state().unwrap();
            let mut l = vec![0.0; v];
            model
                .forward(&mut st, &mut ws, p, Logits::Last, &mut l)
                .unwrap();
            l
        })
        .collect();
    for (a, b) in [(0usize, 1usize), (1, 0), (0, 0)] {
        let mut s2: Vec<_> = (0..2).map(|_| model.new_state().unwrap()).collect();
        let mut o2 = vec![0.0; 2 * v];
        let mut seqs: Vec<(&mut _, &[u32])> = s2
            .iter_mut()
            .zip([a, b])
            .map(|(s, i)| (s, prompts[i].as_slice()))
            .collect();
        model.forward_multi(&mut seqs, &mut ws, &mut o2).unwrap();
        let (d0, d1) = (max_diff(&o2[..v], &alone[a]), max_diff(&o2[v..], &alone[b]));
        eprintln!("cpu ({a},{b}): {d0:.2e} {d1:.2e}");
        assert_eq!((d0, d1), (0.0, 0.0), "cpu ({a},{b})");
    }
}

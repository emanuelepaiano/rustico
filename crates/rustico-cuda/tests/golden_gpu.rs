//! The real model truncated to its first `LAYERS` layers (Engram on layer 1, DeltaNet on 0–2,
//! sparse attention on 3), run entirely on the GPU by the production graph, against the same
//! graph on `CpuBackend` (bit-identical to the M2 reference, `rustico-cpu/tests/golden_backend.rs`).
//! Prompt in batches (one large enough for the SGEMM path), then greedy decode steps.
//! Needs the model in `$RUSTICO_MODELS` and a GPU with ~3 GB free.
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_cuda::{CudaBackend, Device};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model, ModelViews};

const LAYERS: usize = 4;

/// The tests each put ~2.7 GB on the GPU: run them one at a time.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn model() -> GgufModel {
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
#[ignore = "needs the model in $RUSTICO_MODELS and a GPU"]
fn truncated_model_on_gpu_matches_cpu() {
    let _g = gpu_lock();
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return;
    }
    const BASE: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    const DECODE: usize = 4;
    let prompt: Vec<u32> = BASE.iter().cycle().take(48).copied().collect();
    let batches = [3, 3, 2, 40];
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);

    let t = Instant::now();
    let mut o = rustico_cuda::CudaOptions::new(5 << 30);
    o.exact_matvec = true; // the reference's f32 products; q8_1 is checked below
    let gpu = Model::new(CudaBackend::with_options(0, o).unwrap(), &v).unwrap();
    let stats = gpu.backend().pool_stats();
    eprintln!(
        "GPU load {:.1} s, {:.2} GB in the pool",
        t.elapsed().as_secs_f64(),
        stats.in_use as f64 / 1e9
    );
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
    drop(gpu);

    // The default decode path: integer dot products on q8_1 activations (ggml's mmvq) for the
    // batches up to 16 tokens. Only the prompt rows: decode feeds back each run's own token.
    let fast = Model::new(CudaBackend::new(0, 5 << 30).unwrap(), &v).unwrap();
    let got = run(&fast, &prompt, &batches, DECODE);
    let (mut worst, mut same) = (0f64, 0);
    for (a, b) in got.iter().zip(&want).take(prompt.len()) {
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0f64, f64::max)
            / scale;
        worst = worst.max(err);
        same += (argmax(a) == argmax(b)) as usize;
    }
    eprintln!(
        "q8_1 matvec: {} prompt rows, worst {worst:.1e}, same top-1 in {same}",
        prompt.len()
    );
    // Max-abs over the logits of a 4-layer model is harsh on activation rounding (measured
    // 2.8e-1); the full model against llama.cpp (`golden_full`) is the accuracy check
    // (top-1 94.5% vs llama.cpp CUDA 94.7%). Here: no gross error, same top-1 almost everywhere.
    assert!(worst < 0.5, "q8_1 matvec: {worst:.1e}");
    assert!(same * 10 >= prompt.len() * 9);
    rustico_cpu::reference::set_threads(1);
}

/// Decode and prefill speed of the truncated model on the GPU (prints a table; no assertion).
#[test]
#[ignore = "benchmark: needs the model in $RUSTICO_MODELS and a GPU"]
fn bench_truncated_model_gpu() {
    let _g = gpu_lock();
    if Device::count() == 0 {
        return;
    }
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    let gpu = Model::new(CudaBackend::new(0, 5 << 30).unwrap(), &v).unwrap();
    let b = gpu.backend();
    let nv = gpu.dims.n_vocab;
    let prompt: Vec<u32> = (0..512u32).map(|i| 1000 + i * 37 % 50000).collect();
    for pp in [64usize, 512] {
        let mut st = gpu.new_state().unwrap();
        let mut ws = gpu.workspace(pp).unwrap();
        let mut out = vec![0.0f32; nv];
        gpu.forward(&mut st, &mut ws, &prompt[..pp], Logits::Last, &mut out)
            .unwrap();
        let mut st = gpu.new_state().unwrap();
        b.synchronize().unwrap();
        let t = Instant::now();
        gpu.forward(&mut st, &mut ws, &prompt[..pp], Logits::Last, &mut out)
            .unwrap();
        b.synchronize().unwrap();
        let s = t.elapsed().as_secs_f64();
        println!(
            "| prefill {pp} | {:.1} ms | {:.0} tok/s |",
            s * 1e3,
            pp as f64 / s
        );
        let mut ws1 = gpu.workspace(1).unwrap();
        let steps = 32;
        let t = Instant::now();
        let mut tok = 1000u32;
        for _ in 0..steps {
            gpu.forward(&mut st, &mut ws1, &[tok], Logits::Last, &mut out)
                .unwrap();
            tok = argmax(&out) as u32;
        }
        let s = t.elapsed().as_secs_f64() / steps as f64;
        println!(
            "| decode after {pp} | {:.2} ms/token | {:.0} tok/s |",
            s * 1e3,
            1.0 / s
        );
    }
}

/// Time per block op on the real weights (layer 0 DeltaNet, layer 3 sparse attention, layer 1
/// Engram, layer 0 mixer and MoE) for 1 token (decode) and 64 tokens (prefill chunk).
#[test]
#[ignore = "benchmark: needs the model in $RUSTICO_MODELS and a GPU"]
fn bench_block_ops_gpu() {
    use qwen4exp::MixerViews;
    let _g = gpu_lock();
    if Device::count() == 0 {
        return;
    }
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    let d = &v.dims;
    let b = CudaBackend::new(0, 5 << 30).unwrap();
    let ne = d.n_embd;
    let mix = b.prepare_hc_mix(&d.hc, &v.layers[0].attn_mix).unwrap();
    let MixerViews::Recurrent(dv) = &v.layers[0].mixer else {
        panic!("layer 0 is not recurrent")
    };
    let dn = b.prepare_delta_net(&d.delta, dv).unwrap();
    let MixerViews::Sparse(ad, av) = &v.layers[3].mixer else {
        panic!("layer 3 is not sparse")
    };
    let attn = b.prepare_attention(ad, av).unwrap();
    let moe = b.prepare_moe(&d.moe, &v.layers[0].ffn).unwrap();
    let (_, ep) = d.engram.clone().unwrap();
    let eng = b.prepare_engram(&ep, v.engram.as_ref().unwrap()).unwrap();
    let time = |what: &str, n: usize, iters: usize, f: &mut dyn FnMut()| {
        f();
        b.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        b.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("| {what} | {n} | {us:.0} | {:.1} |", us / n as f64);
    };
    println!("| op | tokens | µs | µs/token |\n|---|---:|---:|---:|");
    for n in [1usize, 64, 512] {
        let x = {
            let mut x = b.alloc(n * ne).unwrap();
            let host: Vec<f32> = (0..n * ne)
                .map(|i| ((i % 97) as f32 - 48.0) / 48.0)
                .collect();
            b.upload(&host, &mut x).unwrap();
            x
        };
        let mut res = b.alloc(n * d.hc.width()).unwrap();
        b.hc_init(&d.hc, &x, &mut res, n).unwrap();
        let mut y = b.alloc(n * ne).unwrap();
        let mut inj = b.alloc(n * d.hc.count).unwrap();
        time("hc_mix", n, 20, &mut || {
            b.hc_mix(&d.hc, &mix, &res, &mut y, Some(&mut inj), n)
                .unwrap()
        });
        let mut y2 = b.alloc(n * ne).unwrap();
        let mut ds = b.new_delta_net_state(&d.delta).unwrap();
        time("delta_net", n, 20, &mut || {
            b.delta_net(&d.delta, &dn, &x, &mut ds, &mut y2, n).unwrap()
        });
        // attention after a 512-token context (dense) and the op itself on n more tokens
        let mut st = b.new_attention_state(ad).unwrap();
        let ctx = {
            let mut c = b.alloc(512 * ne).unwrap();
            let host: Vec<f32> = (0..512 * ne)
                .map(|i| ((i % 89) as f32 - 44.0) / 44.0)
                .collect();
            b.upload(&host, &mut c).unwrap();
            c
        };
        let mut yc = b.alloc(512 * ne).unwrap();
        b.sparse_attention(ad, &attn, &ctx, &mut st, &mut yc, 512)
            .unwrap();
        time("sparse_attention (ctx ≥ 512)", n, 10, &mut || {
            b.sparse_attention(ad, &attn, &x, &mut st, &mut y2, n)
                .unwrap()
        });
        time("moe_ffn", n, 20, &mut || {
            b.moe_ffn(&d.moe, &moe, &x, &mut y2, n).unwrap()
        });
        let toks: Vec<u32> = (0..n as u32).map(|i| 1000 + i).collect();
        let mut es = b.new_engram_state(&ep).unwrap();
        time("engram", n, 20, &mut || {
            b.engram(&ep, &eng, &toks, &mut es, &mut res).unwrap()
        });
    }
}

/// The memory plan of the truncated model against the pool: the weights uploaded at load and
/// the dynamic peak (KV, states, workspace, op scratch) of the same run as the golden.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a GPU"]
fn plan_matches_measured_vram() {
    use rustico_moe::PlanOptions;
    let _g = gpu_lock();
    if Device::count() == 0 {
        return;
    }
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    let gpu = Model::new(CudaBackend::new(0, 5 << 30).unwrap(), &v).unwrap();
    let loaded = gpu.backend().pool_stats().in_use as u64;
    let prompt: Vec<u32> = (0..48u32).map(|i| 1000 + i * 31).collect();
    run(&gpu, &prompt, &[3, 3, 2, 40], 4);
    let peak = gpu.backend().pool_stats().peak_in_use as u64;

    // Same shape as the run: batches up to 40 with every logit; the KV cache has grown to its
    // first capacity, 256 positions.
    let mut o = PlanOptions::new(5 << 30, 256);
    o.layers = Some(LAYERS);
    o.max_batch = 40;
    let d = qwen4exp::Dims::from_config(&cfg);
    let p = rustico_moe::plan(m.tensors(), &d, &o).unwrap();
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // Experts in VRAM here: nothing is streamed; the SGEMM tile is allocated lazily on prefill.
    let dyn_pred = p.dynamic.total() - p.dynamic.expert_stream;
    // This test uploads every weight it uses but the token embedding: the VRAM weights of the plan
    // plus the routed experts (which the plan keeps in RAM).
    let weights_meas = loaded;
    let in_ram = |w: &str| p.lines.iter().find(|l| l.what == w).map_or(0, |l| l.bytes);
    let weights_pred = p.bytes_in(rustico_moe::Place::Vram) - p.dynamic.total() - o.reserve
        + in_ram("routed experts");
    let dyn_meas = peak - loaded;
    eprintln!(
        "loaded {:.1} MiB (tile {:.0}); dynamic peak {:.1} MiB measured, {:.1} predicted \
         (kv {:.1}, states {:.1}, workspace {:.1}, op scratch {:.1})",
        mib(loaded),
        mib(p.dynamic.gemm_tile),
        mib(dyn_meas),
        mib(dyn_pred),
        mib(p.dynamic.kv),
        mib(p.dynamic.states),
        mib(p.dynamic.workspace),
        mib(p.dynamic.op_scratch)
    );
    eprintln!(
        "weights {:.1} MiB measured, {:.1} MiB predicted",
        mib(weights_meas),
        mib(weights_pred)
    );
    let werr = (weights_meas as f64 - weights_pred as f64).abs() / weights_pred as f64;
    assert!(werr <= 0.02, "weights: {:.1}% off", werr * 100.0);
    assert!(dyn_pred >= dyn_meas, "plan underestimates the dynamic VRAM");
    assert!(
        dyn_pred as f64 <= 1.5 * dyn_meas as f64,
        "plan overestimates the dynamic VRAM by more than 50%"
    );
}

/// The hybrid MoE (experts in host memory, a few cached in VRAM, the missed ones on the CPU with
/// Q8_K activations; the 40-token batch uploads the experts) against the CPU graph.
#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a GPU"]
fn hybrid_moe_matches_cpu() {
    use rustico_cuda::{CudaOptions, ExpertPlacement};
    let _g = gpu_lock();
    if Device::count() == 0 {
        return;
    }
    const BASE: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    let prompt: Vec<u32> = BASE.iter().cycle().take(48).copied().collect();
    let batches = [3, 3, 2, 40];
    const DECODE: usize = 24;
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);

    let mut o = CudaOptions::new(3 << 30);
    o.experts = ExpertPlacement::Hybrid {
        slots_per_layer: 24,
    };
    o.half_life = 8.0;
    o.exact_matvec = true; // isolates the hybrid split (q8_1 is checked by `golden_full`)
    let gpu = Model::new(CudaBackend::with_options(0, o).unwrap(), &v).unwrap();
    let in_vram = gpu.backend().pool_stats().in_use;
    let got = run(&gpu, &prompt, &batches, DECODE);
    let st = gpu.backend().expert_stats().unwrap();
    eprintln!(
        "hybrid: {:.2} GB in VRAM after load; cache: {} hits, {} misses, byte hit rate {:.1}%, \
         {} uploads",
        in_vram as f64 / 1e9,
        st.hits,
        st.misses,
        100.0 * st.byte_hit_rate(),
        st.uploads
    );
    assert!(st.uploads > 0 && st.hits > 0, "the cache was exercised");

    let cpu = Model::new(CpuBackend::new(), &v).unwrap();
    let want = run(&cpu, &prompt, &batches, DECODE);
    // Only the prompt rows: the decode steps feed back each run's own greedy token, so after a
    // near-tie they no longer see the same input.
    let mut worst = 0f64;
    let mut same = 0;
    for (a, b) in got.iter().zip(&want).take(prompt.len()) {
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0f64, f64::max)
            / scale;
        worst = worst.max(err);
        same += (argmax(a) == argmax(b)) as usize;
    }
    eprintln!(
        "{} prompt rows: worst max-abs error / max |logit| = {worst:.1e}, same top-1 in {same}",
        prompt.len()
    );
    // Q8_K activations on the CPU experts (as llama.cpp computes them) instead of f32: the op
    // itself matches the reference emulating that rounding to 3e-7 (`backend_ops`). Across 4
    // layers of 256-expert top-8 routing, mixing f32 GPU slots with Q8_K CPU experts can flip a
    // single near-tie 8th router entry (~5.2e-2 on row 4 with identical top-1).
    assert!(worst < 6e-2, "worst relative error {worst:.1e}");
    assert!(
        same * 10 >= prompt.len() * 9,
        "top-1 differs in more than 10% of the rows"
    );
}

/// `tokens` in `batches`, every logit row.
fn feed<B: Backend>(
    g: &Model<'_, B>,
    st: &mut qwen4exp::State<B>,
    ws: &mut qwen4exp::Workspace<B>,
    tokens: &[u32],
    batches: &[usize],
) -> Vec<f32> {
    let nv = g.dims.n_vocab;
    let mut rows = Vec::new();
    let mut at = 0;
    for &b in batches {
        let mut out = vec![0.0f32; b * nv];
        g.forward(st, ws, &tokens[at..at + b], Logits::All, &mut out)
            .unwrap();
        rows.extend(out);
        at += b;
    }
    assert_eq!(at, tokens.len());
    rows
}

/// Checkpoint, detour, rewind, continuation = the continuation on a fresh sequence, bit for bit,
/// on the production graph (DeltaNet, Engram and sparse attention layers) and both backends.
fn checkpoint_case<B: Backend>(g: &Model<'_, B>) {
    const BASE: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    let toks: Vec<u32> = BASE.iter().cycle().take(64).copied().collect();
    let (prefix, detour, after) = (&toks[..10], &toks[10..30], &toks[30..41]);
    let mut ws = g.workspace(32).unwrap();
    let mut st = g.new_state().unwrap();
    feed(g, &mut st, &mut ws, prefix, &[3, 7]);
    let cp = g.checkpoint(&st).unwrap();
    assert_eq!(cp.pos, 10);
    feed(g, &mut st, &mut ws, detour, &[20]);
    g.rewind(&mut st, &cp).unwrap();
    assert_eq!(st.pos, 10);
    let got = feed(g, &mut st, &mut ws, after, &[1, 9, 1]);
    // the same checkpoint again (not rewound before it in between)
    g.rewind(&mut st, &cp).unwrap();
    let again = feed(g, &mut st, &mut ws, after, &[1, 9, 1]);
    let mut fresh = g.new_state().unwrap();
    feed(g, &mut fresh, &mut ws, prefix, &[3, 7]);
    let want = feed(g, &mut fresh, &mut ws, after, &[1, 9, 1]);
    assert!(got == want, "continuation after rewind differs");
    assert!(again == want, "second rewind differs");
    eprintln!("checkpoint: {} KiB on the host", cp.bytes() >> 10);
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a GPU"]
fn checkpoint_rewind_matches_fresh_sequence() {
    let _g = gpu_lock();
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = truncated(&m, &cfg);
    checkpoint_case(&Model::new(CpuBackend::new(), &v).unwrap());
    if Device::count() == 0 {
        eprintln!("no CUDA device: GPU part skipped");
        return;
    }
    checkpoint_case(&Model::new(CudaBackend::new(0, 5 << 30).unwrap(), &v).unwrap());
}

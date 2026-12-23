//! Every routed expert in VRAM (`ExpertPlacement::Vram`, cards that hold the whole model) on the
//! first layers of the real model, inside the budget the planner asks for: same logits as the
//! hybrid cache with every expert cached, and no allocation beyond the plan.
//! Needs the model in `$RUSTICO_MODELS` and a GPU.
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_backend::Backend;
use rustico_cuda::{CudaBackend, CudaOptions, Device, ExpertPlacement};
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model, ModelViews};
use rustico_moe::{Place, PlanOptions};

const CTX: usize = 8192;

fn model() -> GgufModel {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

fn layers() -> usize {
    std::env::var("RUSTICO_TEST_LAYERS").map_or(8, |v| v.parse().unwrap())
}

fn views<'m>(m: &'m GgufModel, cfg: &ModelConfig) -> ModelViews<'m> {
    let mut v = qwen4exp::load(m, cfg).unwrap();
    v.layers.truncate(layers());
    v.dims.layers.truncate(layers());
    v
}

/// Options of the smallest budget the planner accepts for batches of `rows`, and that plan.
fn planned(
    m: &GgufModel,
    cfg: &ModelConfig,
    rows: usize,
    resident: bool,
) -> (CudaOptions, rustico_moe::Plan) {
    let mut po = PlanOptions::new(16 << 30, CTX);
    po.layers = Some(layers());
    po.max_batch = rows;
    po.experts_vram = resident;
    (po.cache_k, po.cache_v) = (GgmlType::Q8_0, GgmlType::Q8_0);
    let d = qwen4exp::Dims::from_config(cfg);
    let p = rustico_moe::plan(m.tensors(), &d, &po).unwrap();
    let need = p.vram_fixed + p.expert_cache - po.reserve;
    let mut o = CudaOptions::new(need as usize);
    (o.cache_k, o.cache_v, o.max_ctx) = (po.cache_k, po.cache_v, CTX);
    if !resident {
        // Room for the allocator's rounding and for the passes not to borrow any slot.
        o.vram_budget += 1 << 30;
        o.experts = ExpertPlacement::Hybrid {
            slots_per_layer: p.slots_per_layer(),
        };
    }
    (o, p)
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| 1000 + (i * 7919 + seed) % 60000)
        .collect()
}

/// Largest difference over the largest logit, per pass.
fn errors(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<f32> {
    let max = |i: &mut dyn Iterator<Item = f32>| i.fold(0f32, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.iter().all(|v| v.is_finite()));
            max(&mut x.iter().zip(y).map(|(p, q)| p - q)) / max(&mut y.iter().copied())
        })
        .collect()
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

/// Prefill in chunks of `rows`, then forced single tokens; the last logits of each pass and the
/// seconds of the prefill and of a decode step.
fn run(
    g: &Model<'_, CudaBackend>,
    rows: usize,
    n: usize,
    steps: usize,
) -> (Vec<Vec<f32>>, f64, f64) {
    let mut st = g.new_state().unwrap();
    let mut ws = g.workspace(rows).unwrap();
    let mut l = vec![0.0f32; g.dims.n_vocab];
    let mut out = Vec::new();
    let b = g.backend();
    b.synchronize().unwrap();
    let t = Instant::now();
    for c in tokens(n, 1).chunks(rows) {
        b.prepare_rows(c.len()).unwrap();
        g.forward(&mut st, &mut ws, c, Logits::Last, &mut l)
            .unwrap();
        out.push(l.clone());
    }
    let pp = t.elapsed().as_secs_f64();
    let mut ws1 = g.workspace(1).unwrap();
    let t = Instant::now();
    for tok in tokens(steps, 2) {
        b.prepare_rows(1).unwrap();
        g.forward(&mut st, &mut ws1, &[tok], Logits::Last, &mut l)
            .unwrap();
        out.push(l.clone());
    }
    (out, pp, t.elapsed().as_secs_f64() / steps as f64)
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS and a GPU"]
fn resident_experts_match_the_full_cache_inside_the_plan() {
    if Device::count() == 0 {
        return;
    }
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = views(&m, &cfg);
    let mut got = Vec::new();
    for resident in [true, false] {
        for rows in [512usize, 2048] {
            let (o, p) = planned(&m, &cfg, rows, resident);
            let budget = o.vram_budget;
            let g = Model::new(CudaBackend::with_options(0, o).unwrap(), &v).unwrap();
            let loaded = g.backend().pool_stats().in_use;
            // Cold: the first prompt and the first tokens after the start.
            let (_, pp0, tg0) = run(&g, rows, 4096, 48);
            // An expert enters the cache at its first use: these tokens must find theirs there.
            for _ in 0..if resident { 0 } else { 4 } {
                run(&g, 8, 64, 16);
            }
            let (out, pp, tg) = run(&g, rows, 4096, 48);
            let (again, ..) = run(&g, rows, 4096, 48);
            // Decode-sized batches add up in a fixed order: the same bits every time.
            let at = g.backend().expert_stats().map_or(0, |c| c.misses);
            let (small, ..) = run(&g, 8, 64, 16);
            let at2 = g.backend().expert_stats().map_or(0, |c| c.misses);
            assert_eq!(at2, at, "an expert ran on the CPU");
            eprintln!(
                "  first run: prefill {:.0} tok/s, decode {:.2} ms",
                4096.0 / pp0,
                1e3 * tg0
            );
            let s = g.backend().pool_stats();
            eprintln!(
                "resident {resident}, batch {rows}: prefill {:.0} tok/s, decode {:.2} ms; \
                 budget {} MiB, loaded {}, peak {}; experts {} MiB of the plan",
                4096.0 / pp,
                1e3 * tg,
                budget >> 20,
                loaded >> 20,
                s.peak_in_use >> 20,
                p.experts.total >> 20,
            );
            if resident {
                assert!(s.peak_in_use <= budget);
                assert!(p.bytes_in(Place::Vram) >= loaded as u64);
            }
            got.push((rows, out, again, small));
        }
    }
    for i in 0..2 {
        let (rows, a, a2, small_a) = &got[i];
        let (_, b, b2, small_b) = &got[i + 2];
        assert!(small_a == small_b, "batch {rows}: small batches differ");
        // The prefill sums the experts of a token in any order, and routing amplifies the last
        // bits: two runs of one mode differ too, and the two modes must not differ by more.
        let noise = mean(&errors(a, a2)).max(mean(&errors(b, b2)));
        let diff = mean(&errors(a, b));
        eprintln!("batch {rows}: modes differ by {diff:.1e}, runs of one mode by {noise:.1e}");
        assert!(diff <= 3.0 * noise.max(1e-3), "batch {rows}: {diff:.1e}");
    }
}

//! The full model on the GPU in at most 6 GB (hybrid MoE: experts in RAM, a VRAM cache, missed
//! experts on the CPU) against llama.cpp's logits on the corpus of `tests/golden/logits/prompts`
//! (dumps: `tools/logit-dump/dump-golden.sh`), token by token through the decode path. Same
//! criteria as the reference (D-017): top-1 and mean KL relative to the spread between
//! llama.cpp's own CPU and CUDA runs.
//!
//! `RUSTICO_EXACT_MATVEC=1` uses the f32 matvec instead of the default q8_1 + `dp4a` one;
//! `RUSTICO_KV=f32|f16` the KV cache type instead of the default q8_0; `RUSTICO_KV_RAM=1` the
//! K/V rows in pinned RAM (`--kv-offload ram`).
#![cfg(feature = "golden")]

use std::path::{Path, PathBuf};

use rustico_cuda::{CudaBackend, CudaOptions, Device, ExpertPlacement};
use rustico_gguf::GgmlType;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model};

struct Dump {
    tokens: Vec<u32>,
    n_vocab: usize,
    logits: Vec<f32>,
}

impl Dump {
    fn row(&self, t: usize) -> &[f32] {
        &self.logits[t * self.n_vocab..(t + 1) * self.n_vocab]
    }
}

fn load(mode: &str, name: &str) -> Dump {
    let dir = std::env::var("RUSTICO_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/rustico/golden")
        });
    let p = dir.join(mode).join(format!("{name}.bin"));
    let b = std::fs::read(&p)
        .unwrap_or_else(|e| panic!("{}: {e} (run tools/logit-dump/dump-golden.sh)", p.display()));
    assert_eq!(&b[..4], b"RXL1");
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n, nv) = (u32_at(4) as usize, u32_at(8) as usize);
    let tokens: Vec<u32> = (0..n).map(|i| u32_at(12 + 4 * i)).collect();
    let logits: Vec<f32> = b[12 + 4 * n..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(logits.len(), n * nv);
    Dump {
        tokens,
        n_vocab: nv,
        logits,
    }
}

/// KL(p_want ‖ p_got) of the softmax of two logit rows, in nats.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lw, lg) = (lse(want), lse(got));
    want.iter()
        .zip(got)
        .map(|(&w, &g)| {
            let lpw = w as f64 - lw;
            lpw.exp() * (lpw - (g as f64 - lg))
        })
        .sum()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0
}

#[derive(Default)]
struct Stats {
    n: usize,
    same: usize,
    kl_sum: f64,
    kl_max: f64,
}

impl Stats {
    fn add(&mut self, want: &[f32], got: &[f32]) {
        let k = kl(want, got);
        self.n += 1;
        self.same += (argmax(want) == argmax(got)) as usize;
        self.kl_sum += k;
        self.kl_max = self.kl_max.max(k);
    }
    fn rate(&self) -> f64 {
        self.same as f64 / self.n as f64
    }
    fn mean(&self) -> f64 {
        self.kl_sum / self.n as f64
    }
    fn line(&self) -> String {
        format!(
            "top-1 {:3}/{:3} ({:5.1}%)  KL mean {:.2e} max {:.2e}",
            self.same,
            self.n,
            100.0 * self.rate(),
            self.mean(),
            self.kl_max
        )
    }
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS, the llama.cpp dumps and a GPU"]
fn full_model_on_gpu_matches_llama_cpp() {
    if Device::count() == 0 {
        return;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/logits/prompts");
    let mut names: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();

    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = qwen4exp::Dims::from_config(&cfg);
    // The production setting: 5.8 GiB, the expert cache the plan leaves at this context.
    // The CLI defaults: q8_0 KV cache (`RUSTICO_KV=f32` for the f32 one).
    let kv = match std::env::var("RUSTICO_KV").as_deref() {
        Ok("f32") => GgmlType::F32,
        Ok("f16") => GgmlType::F16,
        Ok("q4_0") => GgmlType::Q4_0,
        _ => GgmlType::Q8_0,
    };
    let mut po = rustico_moe::PlanOptions::new(5_800 << 20, 4096);
    (po.cache_k, po.cache_v) = (kv, kv);
    po.kv_ram = std::env::var("RUSTICO_KV_RAM").is_ok_and(|v| v == "1");
    let plan = rustico_moe::plan(m.tensors(), &d, &po).unwrap();
    let mut o = CudaOptions::new((po.vram_budget - po.reserve) as usize);
    o.experts = ExpertPlacement::Hybrid {
        slots_per_layer: plan.slots_per_layer(),
    };
    o.cpu_threads = 7;
    (o.cache_k, o.cache_v, o.max_ctx) = (kv, kv, po.ctx);
    o.kv_host = po.kv_ram;
    o.kv_cache_blocks = if po.kv_ram { po.kv_cache_blocks } else { 0 };
    o.exact_matvec = std::env::var("RUSTICO_EXACT_MATVEC").is_ok_and(|v| v == "1");
    // `RUSTICO_PREFILL_CPU_SHARE=1`: the CPU computes the uncached experts few tokens use in
    // the batched prefill (60 µs per pair, 7 GB/s upload: the calibration of the reference machine).
    if std::env::var("RUSTICO_PREFILL_CPU_SHARE").is_ok_and(|v| v == "1") {
        o.prefill_cpu_share = Some((60e-6, 1.0 / 7e9));
    }
    let model = Model::load(CudaBackend::with_options(0, o).unwrap(), &m, &cfg).unwrap();
    let peak = model.backend().pool_stats();
    eprintln!(
        "{} slots per layer; {:.2} GB in the VRAM pool after load; {} matvec",
        plan.slots_per_layer(),
        peak.in_use as f64 / 1e9,
        if model.backend().options().exact_matvec {
            "f32"
        } else {
            "q8_1"
        }
    );

    // `RUSTICO_GOLDEN_BATCH=1`: each prompt in one batch instead of token by token.
    let batch = std::env::var("RUSTICO_GOLDEN_BATCH").is_ok_and(|v| v == "1");
    eprintln!(
        "{}",
        if batch {
            "prompts in one batch"
        } else {
            "token by token"
        }
    );
    let (mut all, mut all_cuda) = (Stats::default(), Stats::default());
    let t0 = std::time::Instant::now();
    for name in &names {
        let cpu = load("cpu", name);
        let cuda = load("cuda", name);
        let mut st = model.new_state().unwrap();
        let (mut ours, mut theirs) = (Stats::default(), Stats::default());
        if batch {
            // The whole prompt in one forward pass (the prefill kernels: MMQ, grouped experts).
            let n = cpu.tokens.len();
            let mut ws = model.workspace(n).unwrap();
            let mut logits = vec![0.0f32; n * d.n_vocab];
            model
                .forward(&mut st, &mut ws, &cpu.tokens, Logits::All, &mut logits)
                .unwrap();
            for t in 0..n {
                ours.add(cpu.row(t), &logits[t * d.n_vocab..(t + 1) * d.n_vocab]);
                theirs.add(cpu.row(t), cuda.row(t));
            }
        } else {
            let mut ws = model.workspace(1).unwrap();
            let mut logits = vec![0.0f32; d.n_vocab];
            for (t, &id) in cpu.tokens.iter().enumerate() {
                model
                    .forward(&mut st, &mut ws, &[id], Logits::Last, &mut logits)
                    .unwrap();
                ours.add(cpu.row(t), &logits);
                theirs.add(cpu.row(t), cuda.row(t));
            }
        }
        eprintln!("{name:20} rustico GPU: {}", ours.line());
        eprintln!("{:20} llama CUDA:  {}", "", theirs.line());
        for (a, b) in [(&mut all, ours), (&mut all_cuda, theirs)] {
            a.n += b.n;
            a.same += b.same;
            a.kl_sum += b.kl_sum;
            a.kl_max = a.kl_max.max(b.kl_max);
        }
    }
    let st = model.backend().expert_stats().unwrap();
    eprintln!(
        "{} tokens in {:.1} s; expert cache byte hit rate {:.1}%; peak pool {:.2} GB",
        all.n,
        t0.elapsed().as_secs_f64(),
        100.0 * st.byte_hit_rate(),
        model.backend().pool_stats().peak_in_use as f64 / 1e9
    );
    eprintln!("{:20} rustico GPU: {}", "TOTAL", all.line());
    eprintln!("{:20} llama CUDA:  {}", "", all_cuda.line());
    // D-017 (see rustico-cpu/tests/golden_logits.rs).
    assert!(all.rate() >= all_cuda.rate() - 0.02, "top-1");
    assert!(all.rate() >= 0.90, "top-1 floor");
    assert!(all.mean() <= 2.0 * all_cuda.mean(), "mean KL");
    assert!(model.backend().pool_stats().peak_in_use <= 6 << 30);
}

//! Golden harness: the reference graph against llama.cpp's logits on the corpus of
//! `tests/golden/logits/prompts` (dumps: `tools/logit-dump/dump-golden.sh`). Reports top-1 agreement
//! and KL per prompt, next to the spread between llama.cpp's own CPU and CUDA runs.
#![cfg(feature = "golden")]

use std::path::{Path, PathBuf};

use rustico_cpu::reference::model::Model;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;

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

fn golden_dir() -> PathBuf {
    std::env::var("RUSTICO_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/rustico/golden")
        })
}

fn load(mode: &str, name: &str) -> Dump {
    let p = golden_dir().join(mode).join(format!("{name}.bin"));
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

/// Our logits, same format, under `ref/`: the golden of the backends (M3+).
fn save(name: &str, tokens: &[u32], n_vocab: usize, logits: &[f32]) {
    let dir = golden_dir().join("ref");
    std::fs::create_dir_all(&dir).unwrap();
    let mut b = Vec::with_capacity(12 + 4 * (tokens.len() + logits.len()));
    b.extend_from_slice(b"RXL1");
    b.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    b.extend_from_slice(&(n_vocab as u32).to_le_bytes());
    tokens
        .iter()
        .for_each(|t| b.extend_from_slice(&t.to_le_bytes()));
    logits
        .iter()
        .for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    std::fs::write(dir.join(format!("{name}.bin")), b).unwrap();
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

/// Index of the best logit and its margin over the second best.
fn top2(v: &[f32]) -> (usize, f32) {
    let (mut i1, mut l1, mut l2) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > l1 {
            (l2, i1, l1) = (l1, i, x);
        } else if x > l2 {
            l2 = x;
        }
    }
    (i1, l1 - l2)
}

#[derive(Default, Clone, Copy)]
struct Stats {
    n: usize,
    same: usize,
    kl_sum: f64,
    kl_max: f64,
}

impl Stats {
    fn add(&mut self, want: &[f32], got: &[f32]) -> (bool, f64) {
        let k = kl(want, got);
        let same = top2(want).0 == top2(got).0;
        self.n += 1;
        self.same += same as usize;
        self.kl_sum += k;
        self.kl_max = self.kl_max.max(k);
        (same, k)
    }

    fn merge(&mut self, o: &Stats) {
        self.n += o.n;
        self.same += o.same;
        self.kl_sum += o.kl_sum;
        self.kl_max = self.kl_max.max(o.kl_max);
    }

    fn line(&self) -> String {
        format!(
            "top-1 {:3}/{:3} ({:5.1}%)  KL mean {:.2e} max {:.2e}",
            self.same,
            self.n,
            100.0 * self.same as f64 / self.n as f64,
            self.kl_sum / self.n as f64,
            self.kl_max
        )
    }
}

#[test]
#[ignore]
fn logits_match_llama_cpp_on_corpus() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/logits/prompts");
    let mut names: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert!(!names.is_empty());

    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let tok = rustico_tokenizer::Tokenizer::from_gguf(m.header()).unwrap();
    let mdl = Model::from_model(&m, &cfg).unwrap();

    // The prompts run side by side; each splits its large matrix products over a few threads.
    let cores = std::thread::available_parallelism().unwrap().get();
    rustico_cpu::reference::set_threads(cores.div_ceil(names.len()).max(1));
    let t0 = std::time::Instant::now();
    let results: Vec<(String, Stats, Stats, Vec<String>)> = std::thread::scope(|sc| {
        let handles: Vec<_> = names
            .iter()
            .map(|name| {
                let (mdl, tok, root) = (&mdl, &tok, &root);
                sc.spawn(move || {
                    let cpu = load("cpu", name);
                    let cuda = load("cuda", name);
                    assert_eq!(cpu.tokens, cuda.tokens);
                    let text = std::fs::read_to_string(root.join(format!("{name}.txt"))).unwrap();
                    assert_eq!(tok.encode(&text, true, true), cpu.tokens, "{name}: tokenization");

                    let d = &mdl.dims;
                    let mut st = mdl.new_state();
                    let (mut h, mut norm) = (vec![0.0; d.hc.width()], vec![0.0; d.n_embd]);
                    let mut logits = vec![0.0f32; d.n_vocab];
                    let (mut ours, mut theirs) = (Stats::default(), Stats::default());
                    let mut flips = Vec::new();
                    let mut saved = Vec::with_capacity(cpu.logits.len());
                    let (mut both, mut cuda_flips) = (0usize, 0usize);
                    for (t, &id) in cpu.tokens.iter().enumerate() {
                        mdl.forward_token(&mut st, id, &mut h, &mut norm, |_, _| {}).unwrap();
                        mdl.logits(&norm, &mut logits).unwrap();
                        saved.extend_from_slice(&logits);
                        let (same, k) = ours.add(cpu.row(t), &logits);
                        let (cuda_same, kc) = theirs.add(cpu.row(t), cuda.row(t));
                        cuda_flips += !cuda_same as usize;
                        both += (!same && !cuda_same) as usize;
                        if !same {
                            let (want, margin) = top2(cpu.row(t));
                            flips.push(format!(
                                "{name} token {t}: llama.cpp {want} (margin {margin:.3}), ours {}, KL {k:.2e} | CUDA {} KL {kc:.2e}",
                                top2(&logits).0,
                                top2(cuda.row(t)).0
                            ));
                        }
                    }
                    flips.push(format!(
                        "{name}: {both} positions where both ours and CUDA differ from llama.cpp CPU (CUDA differs at {cuda_flips})"
                    ));
                    save(name, &cpu.tokens, d.n_vocab, &saved);
                    (name.clone(), ours, theirs, flips)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    rustico_cpu::reference::set_threads(1);

    let (mut all, mut all_cuda) = (Stats::default(), Stats::default());
    eprintln!(
        "corpus: {} prompts in {:.0} s",
        names.len(),
        t0.elapsed().as_secs_f64()
    );
    for (name, ours, theirs, flips) in &results {
        eprintln!("{name:20} reference: {}", ours.line());
        eprintln!("{:20} llama CUDA: {}", "", theirs.line());
        for f in flips {
            eprintln!("    {f}");
        }
        all.merge(ours);
        all_cuda.merge(theirs);
    }
    eprintln!("{:20} reference: {}", "TOTAL", all.line());
    eprintln!("{:20} llama CUDA: {}", "", all_cuda.line());

    // D-017: APP.md §10's absolute thresholds (top-1 ≥ 99%, mean KL < 0.01) are not met even by
    // llama.cpp CUDA against llama.cpp CPU on this model, so the criteria are relative to that
    // spread, measured on the same corpus: the reference may not be much further from llama.cpp
    // CPU than llama.cpp's own CUDA backend is.
    let rate = |s: &Stats| s.same as f64 / s.n as f64;
    let mean = |s: &Stats| s.kl_sum / s.n as f64;
    assert!(
        rate(&all) >= rate(&all_cuda) - TOP1_SLACK,
        "top-1 {:.3} vs CUDA {:.3}",
        rate(&all),
        rate(&all_cuda)
    );
    assert!(rate(&all) >= TOP1_MIN, "top-1 {:.3}", rate(&all));
    assert!(
        mean(&all) <= KL_RATIO_MAX * mean(&all_cuda),
        "mean KL {:.2e} vs CUDA {:.2e}",
        mean(&all),
        mean(&all_cuda)
    );
}

/// Top-1 agreement may be this much below llama.cpp CUDA's (observed: 0.6 points below).
const TOP1_SLACK: f64 = 0.02;
/// Floor whatever CUDA does (observed: 94.1%).
const TOP1_MIN: f64 = 0.90;
/// Mean KL at most this multiple of llama.cpp CUDA's (observed: 1.43×).
const KL_RATIO_MAX: f64 = 2.0;

//! The NemoChonk reference against llama.cpp on a small model with random weights, built here.
//! Fixtures in `tests/golden/nemochonk/` come from `tools/nemochonk-toy/build.sh`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rustico_cpu::reference::nemochonk::NemoChonk;
use rustico_cpu::reference::{ggml_round, set_threads};
use rustico_gguf::GgufModel;
use rustico_model::nemochonk::NemoChonkConfig;

/// The same prompt as `build.sh`.
const TOKENS: [u32; 24] = [
    1, 17, 5, 42, 9, 63, 2, 2, 30, 11, 54, 7, 23, 48, 3, 36, 60, 14, 27, 8, 51, 19, 40, 33,
];
#[path = "common/nemochonk_toy.rs"]
mod nemochonk_toy;
use nemochonk_toy::toy;

fn golden_dir(set: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../tests/golden/nemochonk/{set}"))
}

/// The data of an `RXA1` dump.
fn load(path: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..4], b"RXA1");
    let (values, _) = b[40..].as_chunks::<4>();
    values.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

/// The worst error of any token, relative to the largest magnitude of its reference. A value that
/// is not finite gives infinity (`f32::max` would drop a NaN).
fn worst_error(have: &[f32], want: &[f32], tokens: usize) -> f32 {
    assert_eq!(have.len(), want.len());
    let per = want.len() / tokens;
    let mut worst = 0f32;
    for (h, w) in have.chunks(per).zip(want.chunks(per)) {
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (a, b) in h.iter().zip(w) {
            let e = (a - b).abs() / scale;
            if !e.is_finite() {
                return f32::INFINITY;
            }
            worst = worst.max(e);
        }
    }
    worst
}

/// Compares every dumped tensor over all tokens, the worst error relative to the largest
/// magnitude of the reference.
fn compare(set: &str, mxfp4: bool) {
    ggml_round::set_enabled(mxfp4);
    let path = std::env::temp_dir().join(format!(
        "rustico-nemochonk-{set}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, toy(mxfp4)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    cfg.validate_tensors(&model).unwrap();
    let mut net = NemoChonk::new(cfg, &model);

    let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &t in &TOKENS {
        let logits = net
            .forward(t, &mut |name, il, data| {
                let key = if name == "result_norm" {
                    name.to_string()
                } else {
                    format!("{name}-{il}")
                };
                got.entry(key).or_default().extend_from_slice(data);
            })
            .unwrap();
        got.entry("logits".into()).or_default().extend(logits);
    }
    std::fs::remove_file(&path).unwrap();

    let mut compared = 0;
    let mut failures = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(golden_dir(set))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    for file in files {
        let Some(name) = file
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix("#0.bin"))
        else {
            continue;
        };
        let want = load(&file);
        let have = got.get(name).unwrap_or_else(|| panic!("{set}: no {name}"));
        let worst = worst_error(have, &want, TOKENS.len());
        eprintln!("{set} {name}: {worst:.2e}");
        if worst > 1e-5 {
            failures.push(name.to_string());
        }
        compared += 1;
    }
    assert!(compared > 0, "{set}: no fixtures");
    assert!(failures.is_empty(), "{set}: {failures:?} differ");
}

#[test]
fn matches_llama_cpp() {
    compare("f32", false);
    compare("mxfp4", true);
}

/// Writes the toy models for `build.sh` into `RUSTICO_TOY_DIR`.
#[test]
#[ignore = "fixture generation"]
fn write_toy_models() {
    let dir = PathBuf::from(std::env::var("RUSTICO_TOY_DIR").expect("RUSTICO_TOY_DIR"));
    std::fs::write(dir.join("f32.gguf"), toy(false)).unwrap();
    std::fs::write(dir.join("mxfp4.gguf"), toy(true)).unwrap();
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .unwrap()
}

/// `KL(want ‖ have)` of the two next-token distributions.
fn kl(want: &[f32], have: &[f32]) -> f64 {
    let log_softmax = |x: &[f32]| {
        let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
        let sum: f64 = x.iter().map(|&v| (v as f64 - max).exp()).sum();
        let shift = max + sum.ln();
        x.iter().map(move |&v| v as f64 - shift).collect::<Vec<_>>()
    };
    let (p, q) = (log_softmax(want), log_softmax(have));
    p.iter().zip(&q).map(|(&p, &q)| p.exp() * (p - q)).sum()
}

/// The released model: `RUSTICO_NEMOCHONK_GGUF` against the dumps in `RUSTICO_NEMOCHONK_REF`
/// (`tools/nemochonk-toy/real.sh`). Minutes on the CPU.
#[test]
#[ignore = "needs the converted model and llama.cpp dumps"]
fn matches_llama_cpp_on_the_released_model() {
    let env = |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("set {k}")));
    let dir = env("RUSTICO_NEMOCHONK_REF");
    let tokens = std::fs::read(dir.join("tokens.bin")).unwrap();
    let tokens: Vec<u32> = tokens[8..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    cfg.validate_tensors(&model).unwrap();
    let (n_layers, vocab) = (cfg.layers.len(), cfg.n_vocab as usize);
    ggml_round::set_enabled(true);
    set_threads(std::thread::available_parallelism().map_or(1, |n| n.get()));
    // llama.cpp's streams after every layer: the second pass starts each layer from them
    let streams: Vec<Vec<f32>> = (0..n_layers)
        .map(|il| load(&dir.join(format!("l_out-{il}#0.bin"))))
        .collect();

    let mut failures = Vec::new();
    let mut logits = Vec::new();
    for forced in [true, false] {
        let mut net = NemoChonk::new(cfg.clone(), &model);
        let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for (i, &t) in tokens.iter().enumerate() {
            let start = std::time::Instant::now();
            let out = net
                .forward_with(
                    t,
                    &mut |name, il, data| {
                        let key = if name == "result_norm" {
                            name.to_string()
                        } else {
                            format!("{name}-{il}")
                        };
                        got.entry(key).or_default().extend_from_slice(data);
                    },
                    &mut |il, out| {
                        if forced {
                            let n = out.len();
                            out.copy_from_slice(&streams[il][i * n..(i + 1) * n]);
                        }
                    },
                )
                .unwrap();
            got.entry("logits".into()).or_default().extend(out);
            eprintln!("token {i} ({t}): {:.1?}", start.elapsed());
        }
        assert!(got.values().flatten().all(|v| v.is_finite()), "not finite");

        let worst_of = |name: &str| {
            let want = load(&dir.join(format!("{name}#0.bin")));
            worst_error(&got[name], &want, tokens.len())
        };
        let mode = if forced { "layer by layer" } else { "free" };
        eprintln!("--- {mode}");
        for il in 0..n_layers {
            let mut line = format!("layer {il:2}:");
            for name in ["attn_norm", "kqv_out", "ffn_moe_out", "l_out"] {
                let name = format!("{name}-{il}");
                if !dir.join(format!("{name}#0.bin")).exists() {
                    continue;
                }
                let e = worst_of(&name);
                line += &format!("  {name} {e:.1e}");
                // alone, a layer differs only by activations that round the other way
                if forced && e > 3e-2 {
                    failures.push(name);
                }
            }
            eprintln!("{line}");
        }
        eprintln!("result_norm {:.1e}", worst_of("result_norm"));
        logits = got.remove("logits").unwrap();
    }
    assert!(failures.is_empty(), "layer by layer: {failures:?} differ");

    let want = load(&dir.join("logits#0.bin"));
    let have = &logits;
    assert_eq!(have.len(), want.len(), "logits");
    let mut agree = 0;
    let mut max_kl = 0f64;
    for (i, (w, h)) in want.chunks(vocab).zip(have.chunks(vocab)).enumerate() {
        let (a, b, d) = (argmax(w), argmax(h), kl(w, h));
        eprintln!("position {i:2}: top-1 llama.cpp {a} rustico {b}, KL {d:.2e}");
        agree += usize::from(a == b);
        max_kl = max_kl.max(d);
    }
    assert_eq!(agree, tokens.len(), "top-1 differs");
    // free running, the rounding differences of 40 layers add up
    assert!(max_kl < 2e-2, "KL {max_kl:.2e}");
}

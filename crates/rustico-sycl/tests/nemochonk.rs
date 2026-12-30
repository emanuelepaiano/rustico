//! NemoChonk's device forward: against the CPU reference on the toy model, and (ignored) against
//! llama.cpp's dumps and in tokens per second on the released one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustico_cpu::reference::ggml_round;
use rustico_cpu::reference::nemochonk::NemoChonk;
use rustico_cpu::threads::ThreadPool;
use rustico_gguf::{GgmlType, GgufModel};
use rustico_model::nemochonk::NemoChonkConfig;
use rustico_moe::nemochonk::{Options, split};
use rustico_sycl::nemochonk::{Checkpoint, NemoChonkSycl, first_experts, most_used_experts};
use rustico_sycl::{SyclDevice, is_stub};

#[path = "../../rustico-cpu/tests/common/nemochonk_toy.rs"]
mod nemochonk_toy;

/// The worst error of any token, relative to the largest magnitude of its reference.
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

fn key(name: &str, il: usize) -> String {
    if name == "result_norm" {
        name.to_string()
    } else {
        format!("{name}-{il}")
    }
}

#[test]
fn toy_model_matches_the_cpu_reference_with_experts_on_both_sides() {
    if is_stub() {
        eprintln!("skipped: built without oneAPI");
        return;
    }
    const TOKENS: [u32; 12] = [1, 17, 5, 42, 9, 63, 2, 2, 30, 11, 54, 7];
    let path = std::env::temp_dir().join(format!("rustico-nc-sycl-{}.gguf", std::process::id()));
    std::fs::write(&path, nemochonk_toy::toy(true)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();

    ggml_round::set_enabled(true);
    let mut reference = NemoChonk::new(cfg.clone(), &model);
    let mut want: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for &t in &TOKENS {
        let logits = reference
            .forward(t, &mut |name, il, data| {
                want.entry(key(name, il))
                    .or_default()
                    .extend_from_slice(data);
            })
            .unwrap();
        want.entry("logits".into()).or_default().extend(logits);
    }
    want.retain(|k, _| !k.starts_with("indexer_score"));

    // none, some and all of the 16 experts on the device; one token or several at a time
    for (resident, split) in [
        (0, &[1usize; 12][..]),
        (7, &[1; 12]),
        (16, &[1; 12]),
        (7, &[5, 1, 4, 2]),
        (7, &[12]),
    ] {
        let dev = SyclDevice::new(0).expect("device 0");
        // not the first ones: a slot is not the expert's id
        let ids: Vec<u32> = (0..resident).map(|i| (i * 3 + 2) % 16).collect();
        let layers = vec![ids; cfg.layers.len()];
        let mut net = NemoChonkSycl::new(
            dev,
            cfg.clone(),
            &model,
            &layers,
            32,
            12,
            ThreadPool::new(4, None),
        )
        .unwrap();
        let mut st = net.new_state().unwrap();
        // the second run checks that `reset` forgets the first
        for _ in 0..2 {
            net.reset(&mut st).unwrap();
            let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
            let mut at = 0;
            for &n in split {
                let logits = net
                    .forward(
                        &mut st,
                        &TOKENS[at..at + n],
                        true,
                        Some(&mut |name, il, data| {
                            got.entry(key(name, il))
                                .or_default()
                                .extend_from_slice(data);
                        }),
                        None,
                    )
                    .unwrap()
                    .unwrap();
                at += n;
                got.entry("logits".into()).or_default().extend(logits);
            }
            let mut worst = (0f32, String::new());
            for (name, w) in &want {
                // the logits of a chunk are those after its last token
                let e = if name == "logits" {
                    let per = w.len() / TOKENS.len();
                    let mut end = 0;
                    let last: Vec<f32> = split
                        .iter()
                        .flat_map(|&n| {
                            end += n;
                            w[(end - 1) * per..end * per].to_vec()
                        })
                        .collect();
                    worst_error(&got[name], &last, split.len())
                } else {
                    worst_error(&got[name], w, TOKENS.len())
                };
                if e > worst.0 {
                    worst = (e, name.clone());
                }
            }
            eprintln!(
                "{resident} resident, calls {split:?}: worst {} {:.1e}",
                worst.1, worst.0
            );
            assert!(worst.0 <= 3e-2, "{worst:?}");
        }

        // back to a checkpoint, and into another sequence through the exported rows
        net.reset(&mut st).unwrap();
        net.forward(&mut st, &TOKENS[..7], false, None, None)
            .unwrap();
        let cp = net.checkpoint(&st).unwrap();
        let cp = Checkpoint::decode(&cp.encode()).unwrap();
        let rows = net.export_rows(&st, 0, 7).unwrap();
        let next = |net: &mut NemoChonkSycl, st: &mut _| {
            net.forward(st, &TOKENS[7..9], true, None, None)
                .unwrap()
                .unwrap()
        };
        let first = next(&mut net, &mut st);
        net.restore(&mut st, &cp).unwrap();
        assert!(
            first == next(&mut net, &mut st),
            "rewind changes the logits"
        );
        let mut other = net.new_state().unwrap();
        net.import_rows(&mut other, 0, &rows).unwrap();
        net.restore(&mut other, &cp).unwrap();
        assert!(
            first == next(&mut net, &mut other),
            "restore changes the logits"
        );

        // a draft checked in one call: the logits of the calls of one token, and after keeping
        // any part of it the sequence goes on as if the rest had never been run
        net.enable_verify(5).unwrap();
        let one = |net: &mut NemoChonkSycl, st: &mut _, t: usize| {
            net.forward(st, &TOKENS[t..t + 1], true, None, None)
                .unwrap()
                .unwrap()
        };
        net.reset(&mut st).unwrap();
        let alone: Vec<Vec<f32>> = (0..12).map(|t| one(&mut net, &mut st, t)).collect();
        for kept in 0..=5 {
            net.reset(&mut st).unwrap();
            for t in 0..4 {
                one(&mut net, &mut st, t);
            }
            let rows = net.verify(&mut st, &TOKENS[4..9]).unwrap();
            let vocab = alone[4].len();
            let want_argmax: Vec<u32> = rows
                .chunks_exact(vocab)
                .map(|r| {
                    r.iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i as u32)
                        .unwrap()
                })
                .collect();
            assert!(rows == alone[4..9].concat(), "a draft changes the logits");
            net.keep(&mut st, 0).unwrap();
            let mut got_argmax = vec![0u32; 5];
            assert!(
                net.verify_argmax(&mut st, &TOKENS[4..9], &mut got_argmax)
                    .unwrap(),
                "verify_argmax should run on SYCL"
            );
            assert_eq!(
                got_argmax, want_argmax,
                "verify_argmax disagrees with verify"
            );
            net.keep(&mut st, kept).unwrap();
            for (t, alone) in alone.iter().enumerate().skip(4 + kept) {
                let same = one(&mut net, &mut st, t) == *alone;
                assert!(same, "token {t} after keeping {kept}");
            }
        }

        // the resident experts follow the text: others come in, the logits stay right
        net.adapt();
        let logits = &want["logits"];
        let per = logits.len() / TOKENS.len();
        for _ in 0..12 {
            net.reset(&mut st).unwrap();
            for (t, want) in logits.chunks(per).enumerate() {
                let e = worst_error(&one(&mut net, &mut st, t), want, 1);
                assert!(e <= 3e-2, "token {t} with moving experts: {e}");
            }
        }
        eprintln!("{resident} resident: {} swaps", net.stats.swaps);
        assert_eq!(net.stats.swaps > 0, resident == 7);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn toy_model_matches_the_cpu_reference_with_quantized_kv() {
    if is_stub() {
        eprintln!("skipped: built without oneAPI");
        return;
    }
    const TOKENS: [u32; 12] = [1, 17, 5, 42, 9, 63, 2, 2, 30, 11, 54, 7];
    let path = std::env::temp_dir().join(format!("rustico-nc-kv-{}.gguf", std::process::id()));
    std::fs::write(&path, nemochonk_toy::toy(true)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();

    ggml_round::set_enabled(true);
    let mut reference = NemoChonk::new(cfg.clone(), &model);
    let mut want_logits = Vec::new();
    for &t in &TOKENS {
        want_logits.extend(reference.forward(t, &mut |_, _, _| {}).unwrap());
    }

    // The toy model has head_dim = 16 (< 32, so Q8_0 is rejected cleanly; Q8_0 on dim 256 is
    // covered in `tests/mqa.rs`).
    let dev = SyclDevice::new(0).expect("device 0");
    let ids: Vec<u32> = (0..7).map(|i| (i * 3 + 2) % 16).collect();
    let layers = vec![ids; cfg.layers.len()];
    assert!(
        NemoChonkSycl::new_with_kv(
            dev.clone(),
            cfg.clone(),
            &model,
            &layers,
            32,
            12,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            ThreadPool::new(4, None),
        )
        .is_err()
    );

    let (cache_k, cache_v, tol) = (GgmlType::F16, GgmlType::F16, 3e-2f32);
    let mut net = NemoChonkSycl::new_with_kv(
        dev,
        cfg.clone(),
        &model,
        &layers,
        32,
        12,
        cache_k,
        cache_v,
        ThreadPool::new(4, None),
    )
    .unwrap();
    let mut st = net.new_state().unwrap();
    let mut got = Vec::new();
    for &t in &TOKENS {
        got.extend(
            net.forward(&mut st, &[t], true, None, None)
                .unwrap()
                .unwrap(),
        );
    }
    let err = worst_error(&got, &want_logits, TOKENS.len());
    eprintln!("KV {cache_k:?}/{cache_v:?}: worst logits err {err:.2e}");
    assert!(err <= tol, "KV {cache_k:?}/{cache_v:?}: err {err} > {tol}");

    // checkpoint + export_rows / import_rows round-trip with quantized KV
    net.reset(&mut st).unwrap();
    net.forward(&mut st, &TOKENS[..7], false, None, None)
        .unwrap();
    let cp = Checkpoint::decode(&net.checkpoint(&st).unwrap().encode()).unwrap();
    let rows = net.export_rows(&st, 0, 7).unwrap();
    let first = net
        .forward(&mut st, &TOKENS[7..9], true, None, None)
        .unwrap()
        .unwrap();
    let mut other = net.new_state().unwrap();
    net.import_rows(&mut other, 0, &rows).unwrap();
    net.restore(&mut other, &cp).unwrap();
    let second = net
        .forward(&mut other, &TOKENS[7..9], true, None, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        first, second,
        "export/import with KV {cache_k:?}/{cache_v:?}"
    );
    std::fs::remove_file(&path).unwrap();
}

fn env(k: &str) -> PathBuf {
    PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("set {k}")))
}

/// The data of an `RXA1` dump.
fn load(path: &Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..4], b"RXA1");
    b[40..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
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

/// The released model with the planner's split: `RUSTICO_NEMOCHONK_GGUF`, `RUSTICO_NEMOCHONK_REF`
/// (dumps of `tools/nemochonk-toy/real.sh`), `RUSTICO_NEMOCHONK_VRAM_GIB` (default 22),
/// `RUSTICO_NEMOCHONK_THREADS` (default 8).
/// `cargo test --release -p rustico-sycl --test nemochonk released -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU, the converted model and llama.cpp dumps"]
fn released_model_matches_llama_cpp() {
    assert!(!is_stub(), "built without oneAPI");
    let dir = env("RUSTICO_NEMOCHONK_REF");
    let tokens: Vec<u32> = std::fs::read(dir.join("tokens.bin")).unwrap()[8..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    cfg.validate_tensors(&model).unwrap();
    let number = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let ctx = 4096;
    let o = Options {
        vram_budget: (number("RUSTICO_NEMOCHONK_VRAM_GIB", 22) as u64) << 30,
        ram_budget: Some(34 << 30),
        ctx,
        n_seq: 1,
        reserve: 1 << 30,
        cache_k: GgmlType::F32,
        cache_v: GgmlType::F32,
    };
    let plan = split(model.tensors(), &cfg, &o).unwrap();
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let resident = first_experts(&counts);
    let dev = SyclDevice::new(0).expect("device 0");
    let threads = number("RUSTICO_NEMOCHONK_THREADS", 8);
    let start = Instant::now();
    let mut net = NemoChonkSycl::new(
        dev,
        cfg.clone(),
        &model,
        &resident,
        ctx,
        64,
        ThreadPool::new(threads, None),
    )
    .unwrap();
    println!(
        "loaded in {:.1?}: {:.1} of {:.1} GiB of experts on the device, {threads} threads",
        start.elapsed(),
        plan.device_experts as f64 / (1u64 << 30) as f64,
        (plan.device_experts + plan.host_experts) as f64 / (1u64 << 30) as f64
    );

    let (n_layers, vocab) = (cfg.layers.len(), cfg.n_vocab as usize);
    // llama.cpp's streams after every layer: the first pass starts each layer from them
    let streams: Vec<Vec<f32>> = (0..n_layers)
        .map(|il| load(&dir.join(format!("l_out-{il}#0.bin"))))
        .collect();
    let mut failures = Vec::new();
    let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut st = net.new_state().unwrap();
    for (i, &t) in tokens.iter().enumerate() {
        net.forward(
            &mut st,
            &[t],
            true,
            Some(&mut |name, il, data| {
                got.entry(key(name, il))
                    .or_default()
                    .extend_from_slice(data);
            }),
            Some(&mut |il, out| {
                let n = out.len();
                out.copy_from_slice(&streams[il][i * n..(i + 1) * n]);
            }),
        )
        .unwrap();
    }
    println!("--- layer by layer");
    for il in 0..n_layers {
        let mut line = format!("layer {il:2}:");
        for name in ["attn_norm", "kqv_out", "ffn_moe_out", "l_out"] {
            let name = key(name, il);
            let file = dir.join(format!("{name}#0.bin"));
            if !file.exists() {
                continue;
            }
            let e = worst_error(&got[&name], &load(&file), tokens.len());
            line += &format!("  {name} {e:.1e}");
            // The attention sums its softmax over activations rounded in q8_1 blocks, llama.cpp
            // in Q8_K ones, which moves a few heads by some percent; in float the device and
            // the CPU reference agree within 1e-5 (the test below).
            let limit = if name.starts_with("kqv_out") {
                1e-1
            } else {
                3e-2
            };
            if e > limit {
                failures.push(name);
            }
        }
        println!("{line}");
    }
    assert!(failures.is_empty(), "layer by layer: {failures:?} differ");

    net.reset(&mut st).unwrap();
    let mut logits = Vec::new();
    for &t in &tokens {
        logits.extend(
            net.forward(&mut st, &[t], true, None, None)
                .unwrap()
                .unwrap(),
        );
    }
    let want = load(&dir.join("logits#0.bin"));
    assert_eq!(logits.len(), want.len());
    let (mut agree, mut max_kl) = (0, 0f64);
    for (i, (w, h)) in want.chunks(vocab).zip(logits.chunks(vocab)).enumerate() {
        let (a, b, d) = (argmax(w), argmax(h), kl(w, h));
        println!("position {i:2}: top-1 llama.cpp {a} rustico {b}, KL {d:.2e}");
        agree += usize::from(a == b);
        max_kl = max_kl.max(d);
    }
    assert_eq!(agree, tokens.len(), "top-1 differs");
    assert!(max_kl < 2e-2, "KL {max_kl:.2e}");

    // speed: a long prompt in chunks, then greedy decode
    for run in 0..3 {
        net.reset(&mut st).unwrap();
        net.stats = Default::default();
        let prompt: Vec<u32> = tokens.iter().copied().cycle().take(256).collect();
        let start = Instant::now();
        let mut next = 0;
        for part in prompt.chunks(64) {
            next = argmax(
                &net.forward(&mut st, part, true, None, None)
                    .unwrap()
                    .unwrap(),
            ) as u32;
        }
        let pp = start.elapsed().as_secs_f64();
        net.stats = Default::default();
        let n = 32;
        let start = Instant::now();
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(next);
            next = argmax(
                &net.forward(&mut st, &[next], true, None, None)
                    .unwrap()
                    .unwrap(),
            ) as u32;
        }
        let secs = start.elapsed().as_secs_f64();
        let s = net.stats;
        println!(
            "run {run}: prompt {:.1} tok/s ({} tokens), decode {:.2} tok/s, CPU experts {:.0} \
             ms/token, {:.0} on the device and {:.0} on the host a token",
            prompt.len() as f64 / pp,
            prompt.len(),
            n as f64 / secs,
            s.host_seconds * 1e3 / n as f64,
            s.device_experts as f64 / n as f64,
            s.host_experts as f64 / n as f64,
        );
    }
}

/// Where the device's distance from llama.cpp comes from: with float matrix-vector products on the
/// device and no rounding emulation on the CPU, the two dense paths are the same arithmetic.
#[test]
#[ignore = "needs the GPU and the converted model; minutes"]
fn released_model_in_float_matches_the_cpu_reference() {
    assert!(!is_stub(), "built without oneAPI");
    let dir = env("RUSTICO_NEMOCHONK_REF");
    let tokens: Vec<u32> = std::fs::read(dir.join("tokens.bin")).unwrap()[8..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .take(6)
        .collect();
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    let n_layers = cfg.layers.len();
    // both start every layer from llama.cpp's streams
    let streams: Vec<Vec<f32>> = (0..n_layers)
        .map(|il| load(&dir.join(format!("l_out-{il}#0.bin"))))
        .collect();
    let forced = |i: usize, il: usize, out: &mut [f32]| {
        let n = out.len();
        out.copy_from_slice(&streams[il][i * n..(i + 1) * n]);
    };

    ggml_round::set_enabled(false);
    rustico_cpu::reference::set_threads(8);
    let mut reference = NemoChonk::new(cfg.clone(), &model);
    let mut want: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (i, &t) in tokens.iter().enumerate() {
        reference
            .forward_with(
                t,
                &mut |name, il, data| {
                    want.entry(key(name, il))
                        .or_default()
                        .extend_from_slice(data);
                },
                &mut |il, out| forced(i, il, out),
            )
            .unwrap();
    }

    let dev = SyclDevice::new(0).expect("device 0");
    dev.set_integer_matvec(false);
    // every expert on the host: only the dense path is compared
    let mut net = NemoChonkSycl::new(
        dev,
        cfg.clone(),
        &model,
        &vec![Vec::new(); n_layers],
        64,
        1,
        ThreadPool::new(8, None),
    )
    .unwrap();
    let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut st = net.new_state().unwrap();
    for (i, &t) in tokens.iter().enumerate() {
        net.forward(
            &mut st,
            &[t],
            false,
            Some(&mut |name, il, data| {
                got.entry(key(name, il))
                    .or_default()
                    .extend_from_slice(data);
            }),
            Some(&mut |il, out| forced(i, il, out)),
        )
        .unwrap();
    }
    let mut failures = Vec::new();
    for il in 0..n_layers {
        let mut line = format!("layer {il:2}:");
        // the experts are Q8 on the device side, so the FFN side of MoE layers is left out
        for name in ["attn_norm", "kqv_out"] {
            let name = key(name, il);
            if let Some(w) = want.get(&name) {
                let e = worst_error(&got[&name], w, tokens.len());
                line += &format!("  {name} {e:.1e}");
                if e > 1e-4 {
                    failures.push(name);
                }
            }
        }
        println!("{line}");
    }
    assert!(failures.is_empty(), "{failures:?} differ");
}

/// How much choosing the resident experts by use would keep on the device, and what a call of
/// several tokens costs. `RUSTICO_NEMOCHONK_TRAIN_IDS` and `_EVAL_IDS`: files of token ids.
#[test]
#[ignore = "measurement, needs the released model and the GPU"]
fn expert_usage_and_call_cost() {
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    let ids = |k: &str| -> Vec<u32> {
        std::fs::read_to_string(env(k))
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect()
    };
    let (train, eval) = (
        ids("RUSTICO_NEMOCHONK_TRAIN_IDS"),
        ids("RUSTICO_NEMOCHONK_EVAL_IDS"),
    );
    let ctx = 8192;
    let plan = split(
        model.tensors(),
        &cfg,
        &Options {
            vram_budget: 22 << 30,
            ram_budget: Some(28 << 30),
            ctx,
            n_seq: 1,
            reserve: 1 << 30,
            cache_k: GgmlType::F32,
            cache_v: GgmlType::F32,
        },
    )
    .unwrap();
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let n_expert = cfg.n_expert as usize;
    let dev = SyclDevice::new(0).unwrap();
    let mut net = NemoChonkSycl::new(
        dev,
        cfg,
        &model,
        &first_experts(&counts),
        ctx,
        64,
        ThreadPool::new(8, None),
    )
    .unwrap();
    let mut st = net.new_state().unwrap();
    let feed = |net: &mut NemoChonkSycl, st: &mut _, tokens: &[u32]| {
        for part in tokens.chunks(64) {
            net.forward(st, part, false, None, None).unwrap();
        }
    };
    feed(&mut net, &mut st, &train);
    let seen = std::mem::take(&mut net.usage);
    net.usage = seen.iter().map(|u| vec![0; u.len()]).collect();
    net.reset(&mut st).unwrap();
    feed(&mut net, &mut st, &eval);
    let chosen = most_used_experts(&seen, &counts, n_expert);
    let first = first_experts(&counts);
    let covered = |set: &[Vec<u32>]| {
        let (mut on, mut all) = (0, 0);
        for (used, set) in net.usage.iter().zip(set) {
            on += set
                .iter()
                .filter_map(|&e| used.get(e as usize))
                .sum::<u64>();
            all += used.iter().sum::<u64>();
        }
        100.0 * on as f64 / all as f64
    };
    println!(
        "{} + {} tokens; resident {:.0}% of the experts; uses on the device: first {:.1}%, most \
         used {:.1}%",
        train.len(),
        eval.len(),
        100.0 * counts.iter().sum::<usize>() as f64 / (28.0 * 512.0),
        covered(&first),
        covered(&chosen)
    );
    // greedy-like calls of 1, 4 and 8 tokens, on tokens the experts are warm for
    for n in [1usize, 4, 8, 1, 4, 8] {
        let start = Instant::now();
        let calls = 24;
        for i in 0..calls {
            let at = (i * n) % (eval.len() - n);
            net.forward(&mut st, &eval[at..at + n], true, None, None)
                .unwrap();
        }
        println!(
            "{n} token(s) a call: {:.1} ms a call",
            start.elapsed().as_secs_f64() * 1e3 / calls as f64
        );
    }
}

/// A prompt past the indexer's `top_k` cells against llama.cpp. `RUSTICO_NEMOCHONK_LONG`: the
/// tool `tools/logit-dump` output cut to the last positions (`RXL1`, the logits of the last
/// rows only).
#[test]
#[ignore = "needs the released model, a long llama.cpp dump and the GPU"]
fn long_context_matches_llama_cpp() {
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    let dump = std::fs::read(env("RUSTICO_NEMOCHONK_LONG")).unwrap();
    assert_eq!(&dump[..4], b"RXL1");
    let word = |at: usize| u32::from_le_bytes(dump[at..at + 4].try_into().unwrap()) as usize;
    let (n, n_vocab) = (word(4), word(8));
    let tokens: Vec<u32> = (0..n).map(|i| word(12 + 4 * i) as u32).collect();
    let at = 12 + 4 * n;
    let rows: Vec<f32> = dump[at..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let last = rows.len() / n_vocab;
    let top_k = cfg.indexer_top_k as usize;
    assert!(n - last > top_k, "{n} tokens do not pass {top_k} cells");

    let plan = split(
        model.tensors(),
        &cfg,
        &Options {
            vram_budget: 22 << 30,
            ram_budget: Some(28 << 30),
            ctx: 8192,
            n_seq: 1,
            reserve: 1 << 30,
            cache_k: GgmlType::F32,
            cache_v: GgmlType::F32,
        },
    )
    .unwrap();
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let dev = SyclDevice::new(0).unwrap();
    let mut net = NemoChonkSycl::new(
        dev,
        cfg,
        &model,
        &first_experts(&counts),
        8192,
        64,
        ThreadPool::new(8, None),
    )
    .unwrap();
    let mut st = net.new_state().unwrap();
    for part in tokens[..n - last].chunks(64) {
        net.forward(&mut st, part, false, None, None).unwrap();
    }
    let (mut same, mut worst) = (0, 0f64);
    for (i, want) in rows.chunks_exact(n_vocab).enumerate() {
        let got = net
            .forward(&mut st, &tokens[n - last + i..][..1], true, None, None)
            .unwrap()
            .unwrap();
        let (a, b) = (argmax(want), argmax(&got));
        let d = kl(want, &got);
        println!(
            "position {}: top-1 llama.cpp {a} rustico {b}, KL {d:.2e}",
            n - last + i
        );
        same += usize::from(a == b);
        worst = worst.max(d);
    }
    println!("{same}/{last} top-1, worst KL {worst:.2e}");
    // Past `top_k` the integer activations (q8_1 against llama.cpp's Q8_K) show up to about
    // 6e-2 on the released model; 2e-2 with float matvecs.
    assert!(same * 10 >= last * 9 && worst < 1e-1);
}

/// Prompt and decode speed on real text, teacher forced: `RUSTICO_NEMOCHONK_LONG` gives the
/// tokens, `RUSTICO_NEMOCHONK_USAGE` (a usage file of the CLI) the resident experts, and the
/// logits go to `RUSTICO_NEMOCHONK_OUT` to compare two builds.
#[test]
#[ignore = "measurement, needs the released model and the GPU"]
fn speed_on_real_text() {
    let model = GgufModel::open(env("RUSTICO_NEMOCHONK_GGUF")).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();
    let dump = std::fs::read(env("RUSTICO_NEMOCHONK_LONG")).unwrap();
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let tokens: Vec<u32> = (0..word(&dump, 4) as usize)
        .map(|i| word(&dump, 12 + 4 * i))
        .collect();
    let number = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let o = Options {
        vram_budget: (number("RUSTICO_NEMOCHONK_VRAM_MIB", 22 << 10) as u64) << 20,
        ram_budget: None,
        ctx: 4096,
        n_seq: 1,
        reserve: 1 << 30,
        cache_k: GgmlType::F32,
        cache_v: GgmlType::F32,
    };
    let plan = split(model.tensors(), &cfg, &o).unwrap();
    let counts: Vec<usize> = plan.resident.iter().map(|&n| n as usize).collect();
    let mut usage = Vec::new();
    if let Some(p) = std::env::var_os("RUSTICO_NEMOCHONK_USAGE") {
        let b = std::fs::read(p).unwrap();
        let mut at = 8;
        for _ in 0..word(&b, 4) {
            let n = word(&b, at) as usize;
            at += 4;
            let layer = b[at..at + 8 * n].chunks_exact(8);
            usage.push(
                layer
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            );
            at += 8 * n;
        }
    }
    let n_expert = cfg.n_expert as usize;
    let mut net = NemoChonkSycl::new(
        SyclDevice::new(0).unwrap(),
        cfg,
        &model,
        &most_used_experts(&usage, &counts, n_expert),
        4096,
        64,
        ThreadPool::new(number("RUSTICO_NEMOCHONK_THREADS", 8), None),
    )
    .unwrap();
    // short, so that a few passes show when the page cache and the clocks have settled
    const PROMPT: usize = 64;
    const DECODE: usize = 48;
    let (n, mut logits) = (DECODE as f64, Vec::new());
    for pass in 0..5 {
        logits.clear();
        let mut st = net.new_state().unwrap();
        let start = Instant::now();
        for part in tokens[..PROMPT].chunks(64) {
            net.forward(&mut st, part, false, None, None).unwrap();
        }
        let pp = start.elapsed().as_secs_f64();
        net.stats = Default::default();
        let start = Instant::now();
        for t in &tokens[PROMPT..PROMPT + DECODE] {
            let row = net.forward(&mut st, &[*t], true, None, None).unwrap();
            logits.extend(row.unwrap());
        }
        let ms = start.elapsed().as_secs_f64() * 1e3 / n;
        let s = net.stats;
        println!(
            "pass {pass}: prompt {:.1} tok/s, decode {ms:.1} ms/token ({:.1} tok/s), CPU experts {:.1} ms, {:.1} device and {:.1} host experts a token",
            PROMPT as f64 / pp,
            1e3 / ms,
            s.host_seconds * 1e3 / n,
            s.device_experts as f64 / n,
            s.host_experts as f64 / n,
        );
    }
    // what a call of several tokens costs (the verification of a draft), on the same text; the
    // logits are those of the last token only
    for pass in 0..3 {
        let mut line = format!("calls, pass {pass}:");
        for n in [1, 2, 3, 4, 8] {
            let mut st = net.new_state().unwrap();
            net.forward(&mut st, &tokens[..PROMPT], false, None, None)
                .unwrap();
            net.stats = Default::default();
            let start = Instant::now();
            for call in tokens[PROMPT..PROMPT + DECODE].chunks(n) {
                net.forward(&mut st, call, true, None, None).unwrap();
            }
            let per_call = 1e3 / (DECODE / n) as f64;
            line += &format!(
                "  {n} tokens {:.1} ms (CPU experts {:.1})",
                start.elapsed().as_secs_f64() * per_call,
                net.stats.host_seconds * per_call
            );
        }
        println!("{line}");
    }
    if let Some(p) = std::env::var_os("RUSTICO_NEMOCHONK_OUT") {
        let raw: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(p, raw).unwrap();
    }
}

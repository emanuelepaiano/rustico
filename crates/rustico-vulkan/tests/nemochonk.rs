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
use rustico_nemochonk::{NemoDevice, kv_row_bytes};
use rustico_vulkan::nemochonk::VulkanNemo;
use rustico_vulkan::nemochonk::{Checkpoint, NemoChonkVk, first_experts};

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
    if rustico_vulkan::enumerate().map_or(true, |d| d.is_empty()) {
        eprintln!("no device, skipped");
        return;
    }
    const TOKENS: [u32; 12] = [1, 17, 5, 42, 9, 63, 2, 2, 30, 11, 54, 7];
    let path = std::env::temp_dir().join(format!("rustico-nc-vulkan-{}.gguf", std::process::id()));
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
        let dev = device();
        // not the first ones: a slot is not the expert's id
        let ids: Vec<u32> = (0..resident).map(|i| (i * 3 + 2) % 16).collect();
        let layers = vec![ids; cfg.layers.len()];
        let mut net = NemoChonkVk::new(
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
        let next = |net: &mut NemoChonkVk, st: &mut _| {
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
        let one = |net: &mut NemoChonkVk, st: &mut _, t: usize| {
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
            assert!(rows == alone[4..9].concat(), "a draft changes the logits");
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
/// `cargo test --release -p rustico-vulkan --test nemochonk released -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU, the converted model and llama.cpp dumps"]
fn released_model_matches_llama_cpp() {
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
    let dev = device();
    let threads = number("RUSTICO_NEMOCHONK_THREADS", 8);
    let start = Instant::now();
    let mut net = NemoChonkVk::new(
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
    let dev = device();
    let mut net = NemoChonkVk::new(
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

/// `RUSTICO_VK_DEVICE` (default 0): see `rustico hw`.
fn device() -> VulkanNemo {
    let index = std::env::var("RUSTICO_VK_DEVICE").map_or(0, |v| v.parse().unwrap());
    let dev = VulkanNemo::new(index).expect("Vulkan device");
    eprintln!("device {index}: {}", dev.device().info().name);
    dev
}

#[test]
fn quantized_kv_f16_and_q8_0_match_reference() {
    if rustico_vulkan::enumerate().map_or(true, |d| d.is_empty()) {
        eprintln!("no device, skipped");
        return;
    }
    const TOKENS: [u32; 12] = [1, 17, 5, 42, 9, 63, 2, 2, 30, 11, 54, 7];
    let path = std::env::temp_dir().join(format!("rustico-nc-vk-kv-{}.gguf", std::process::id()));
    std::fs::write(&path, nemochonk_toy::toy(true)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = NemoChonkConfig::from_header(model.header()).unwrap();

    ggml_round::set_enabled(true);
    let mut reference = NemoChonk::new(cfg.clone(), &model);
    let mut want_logits = Vec::new();
    for &t in &TOKENS {
        want_logits.extend(reference.forward(t, &mut |_, _, _| {}).unwrap());
    }

    let dev = device();
    let ids: Vec<u32> = (0..7).map(|i| (i * 3 + 2) % 16).collect();
    let layers = vec![ids; cfg.layers.len()];
    let mut net = NemoChonkVk::new_with_kv(
        dev,
        cfg.clone(),
        &model,
        &layers,
        32,
        12,
        GgmlType::F16,
        GgmlType::F16,
        ThreadPool::new(4, None),
    )
    .unwrap();
    let mut st = net.new_state().unwrap();
    let mut got_logits = Vec::new();
    for &t in &TOKENS {
        got_logits.extend(
            net.forward(&mut st, &[t], true, None, None)
                .unwrap()
                .unwrap(),
        );
    }
    let err = worst_error(&got_logits, &want_logits, TOKENS.len());
    eprintln!("Vulkan KV F16/F16 toy model worst logits err: {err:.2e}");
    assert!(err <= 3e-2, "Vulkan KV F16/F16 err {err}");
    std::fs::remove_file(&path).unwrap();

    // Direct kernel test at real NemoChonk head_dim = 256 for F16 and Q8_0 (dense & sparse).
    let dev = device();
    let (heads, dim, n_rows) = (4usize, 256usize, 12usize);
    let mut rng = 0x1234_5678u64;
    let mut next_f32 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let q_host: Vec<f32> = (0..heads * dim).map(|_| next_f32()).collect();
    let k_host: Vec<f32> = (0..n_rows * dim).map(|_| next_f32()).collect();
    let v_host: Vec<f32> = (0..n_rows * dim).map(|_| next_f32()).collect();
    let w_host: Vec<f32> = (0..heads).map(|_| next_f32().abs() + 0.1).collect();
    let write_f32 = |d: &VulkanNemo, vals: &[f32]| {
        let b = d.alloc(4 * vals.len()).unwrap();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        d.buf_write_at(&b, 0, &bytes).unwrap();
        b
    };
    let read_f32 = |d: &VulkanNemo, b: &_, n: usize| {
        let mut raw = vec![0u8; 4 * n];
        d.buf_read_at(b, 0, &mut raw).unwrap();
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<f32>>()
    };
    let q_buf = write_f32(&dev, &q_host);
    let k_src = write_f32(&dev, &k_host);
    let v_src = write_f32(&dev, &v_host);
    let w_buf = write_f32(&dev, &w_host);
    let ids_buf = dev.alloc(4 * n_rows).unwrap();
    let scratch = dev.alloc(4 * heads * n_rows).unwrap();
    let out_f32 = dev.alloc(4 * heads * dim).unwrap();
    let out_q = dev.alloc(4 * heads * dim).unwrap();
    let score_f32 = dev.alloc(4 * n_rows).unwrap();
    let score_f16 = dev.alloc(4 * n_rows).unwrap();

    // Indexer F16 vs F32
    let idx_f16 = dev
        .alloc(n_rows * kv_row_bytes(dim, GgmlType::F16).unwrap())
        .unwrap();
    dev.kv_store(&k_src, &idx_f16, 0, n_rows, dim, GgmlType::F16)
        .unwrap();
    dev.indexer_scores_kv(
        &q_buf,
        &w_buf,
        &k_src,
        &score_f32,
        heads,
        dim,
        n_rows,
        GgmlType::F32,
    )
    .unwrap();
    dev.indexer_scores_kv(
        &q_buf,
        &w_buf,
        &idx_f16,
        &score_f16,
        heads,
        dim,
        n_rows,
        GgmlType::F16,
    )
    .unwrap();
    let idx_err = worst_error(
        &read_f32(&dev, &score_f16, n_rows),
        &read_f32(&dev, &score_f32, n_rows),
        1,
    );
    eprintln!("Vulkan indexer F16 err: {idx_err:.2e}");
    assert!(idx_err < 2e-3, "indexer F16 err {idx_err}");

    let sparse: Vec<u32> = vec![0, 2, 5, 7, 11];
    for (ty, tol) in [(GgmlType::F16, 2e-3f32), (GgmlType::Q8_0, 2e-2f32)] {
        let rb = kv_row_bytes(dim, ty).unwrap();
        let k_q = dev.alloc(n_rows * rb).unwrap();
        let v_q = dev.alloc(n_rows * rb).unwrap();
        dev.kv_store(&k_src, &k_q, 0, n_rows, dim, ty).unwrap();
        dev.kv_store(&v_src, &v_q, 0, n_rows, dim, ty).unwrap();
        for (label, cells, n) in [
            ("dense", None, n_rows),
            ("sparse", Some(sparse.as_slice()), sparse.len()),
        ] {
            dev.mqa_attend_kv(
                &q_buf,
                &k_src,
                &v_src,
                cells,
                n,
                &ids_buf,
                &scratch,
                &out_f32,
                heads,
                dim,
                GgmlType::F32,
                GgmlType::F32,
            )
            .unwrap();
            dev.mqa_attend_kv(
                &q_buf, &k_q, &v_q, cells, n, &ids_buf, &scratch, &out_q, heads, dim, ty, ty,
            )
            .unwrap();
            let err = worst_error(
                &read_f32(&dev, &out_q, heads * dim),
                &read_f32(&dev, &out_f32, heads * dim),
                heads,
            );
            eprintln!("Vulkan MQA {ty:?} {label} err: {err:.2e}");
            assert!(err < tol, "Vulkan MQA {ty:?} {label} err {err}");
        }
    }
}

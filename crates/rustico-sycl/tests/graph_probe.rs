//! How much a SYCL graph of the decode step could save (`--ignored`, a measurement, not a check):
//! the whole model on a Level Zero device, one decode step recorded into a graph and replayed,
//! against the same steps run eagerly. The replay repeats the same step (same position, same
//! token): a timing, not a correct decode. The last command of the step (the logits download into
//! pageable host memory) crashes the replay on the B60 (compute-runtime 26.44): it is left out of
//! the graph and timed eagerly after each replay, as a real graph decode would do.
//! `RUSTICO_SYCL_DEVICE` (default 2, the B60 on Level Zero with oneAPI's environment).
//! Results: docs/bench/2026-12-17-sycl-graph-probe.md.
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model};
use rustico_sycl::SyclBackend;

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS (or $RUSTICO_GRAPH_MODEL) and a Level Zero SYCL device"]
fn graph_replay_against_eager_decode() {
    let p = std::env::var("RUSTICO_GRAPH_MODEL").unwrap_or_else(|_| {
        let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
        format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    });
    let m = GgufModel::open(Path::new(&p)).unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let v = qwen4exp::load(&m, &cfg).unwrap();
    let idx = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = Model::new(SyclBackend::new(idx).unwrap(), &v).unwrap();
    let dev = g.backend().device();
    let use_argmax = std::env::var_os("RUSTICO_GRAPH_LOGITS").is_none();
    let nv = g.dims.n_vocab;
    let mut st = g.new_state().unwrap();
    let mut ws = g.workspace(64).unwrap();
    let prompt: Vec<u32> = (0..64u32).map(|i| 1000 + 37 * i).collect();
    let mut prompt_out = vec![0.0f32; if use_argmax { prompt.len() } else { nv }];
    let mut out = vec![0.0f32; if use_argmax { 1 } else { nv }];
    let mode = if use_argmax {
        Logits::Argmax
    } else {
        Logits::Last
    };
    g.forward(&mut st, &mut ws, &prompt, mode, &mut prompt_out)
        .unwrap();
    let n = 64;
    let mut eager = f64::MAX;
    for _ in 0..2 {
        let t = Instant::now();
        for i in 0..n {
            g.forward(&mut st, &mut ws, &[2000 + i as u32], mode, &mut out)
                .unwrap();
        }
        eager = eager.min(t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
    // the size of a step, then the step without its last command (the host download)
    dev.graph_begin(0).unwrap();
    g.forward(&mut st, &mut ws, &[3000], mode, &mut out)
        .unwrap();
    let all = dev.graph_end().unwrap();
    dev.graph_begin(all - 1).unwrap();
    g.forward(&mut st, &mut ws, &[3000], mode, &mut out)
        .unwrap();
    let nodes = dev.graph_end().unwrap();
    let dl_bytes = if use_argmax { 8 } else { 4 * nv };
    let logits = dev.alloc(dl_bytes).unwrap();
    let mut host = vec![0u8; dl_bytes];
    let (mut with_dl, mut bare) = (f64::MAX, f64::MAX);
    for _ in 0..2 {
        let t = Instant::now();
        for _ in 0..n {
            dev.graph_replay(1, false).unwrap();
            logits.read(&mut host).unwrap();
        }
        with_dl = with_dl.min(t.elapsed().as_secs_f64() * 1e3 / n as f64);
        let t = Instant::now();
        dev.graph_replay(n, false).unwrap();
        bare = bare.min(t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
    eprintln!(
        "{all} commands per decode step (mode={:?}, dl={} B); eager {eager:.2} ms/token \
         ({:.1} tok/s); graph of {nodes} + download {with_dl:.2} ms/token ({:.1} tok/s); \
         graph alone {bare:.2} ms/token ({:.1} tok/s)",
        mode,
        dl_bytes,
        1e3 / eager,
        1e3 / with_dl,
        1e3 / bare,
    );
}

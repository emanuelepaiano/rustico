//! The production graph (`rustico_model::qwen4exp::Model`) on `CpuBackend` gives bit for bit the
//! logits of the M2 reference run token by token: a prompt in batches (every token of a batch
//! through layer 0, then layer 1, ...; state carried across batches), then decode steps.
//! Needs the model in `$RUSTICO_MODELS`.
#![cfg(feature = "golden")]

use std::path::Path;

use rustico_cpu::CpuBackend;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{Logits, Model};

fn model() -> GgufModel {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len())
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
        .unwrap() as u32
}

fn same_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let diff = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(diff, 0, "{what}: {diff} logits differ");
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS"]
fn batched_backend_equals_reference() {
    use rustico_cpu::reference::model::Model as Reference;
    // Some prompt tokens (from the greedy golden); the comparison needs no tokenizer.
    const TOKENS: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    const DECODE: usize = 2;
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();

    // Graph: prompt in batches of 3, 3, 2 with every logit, then greedy steps with the last one.
    let g = Model::load(CpuBackend::new(), &m, &cfg).unwrap();
    let nv = g.dims.n_vocab;
    let mut st = g.new_state().unwrap();
    let mut ws = g.workspace(3).unwrap();
    let mut got = vec![0.0f32; TOKENS.len() * nv];
    for (i, batch) in TOKENS.chunks(3).enumerate() {
        let out = &mut got[i * 3 * nv..(i * 3 + batch.len()) * nv];
        g.forward(&mut st, &mut ws, batch, Logits::All, out)
            .unwrap();
    }
    let mut next = argmax(&got[(TOKENS.len() - 1) * nv..]);
    let mut got_decode = Vec::new();
    for _ in 0..DECODE {
        let mut l = vec![0.0f32; nv];
        g.forward(&mut st, &mut ws, &[next], Logits::Last, &mut l)
            .unwrap();
        next = argmax(&l);
        got_decode.push(l);
    }
    assert_eq!(st.pos, TOKENS.len() + DECODE);
    assert!(
        g.forward(&mut st, &mut ws, &TOKENS[..4], Logits::None, &mut [])
            .is_err()
    );

    // Reference, token by token.
    let r = Reference::from_model(&m, &cfg).unwrap();
    let d = &r.dims;
    let mut rs = r.new_state();
    let (mut h, mut norm) = (vec![0.0; d.hc.width()], vec![0.0; d.n_embd]);
    let mut want = vec![0.0f32; nv];
    for (t, &tok) in TOKENS.iter().enumerate() {
        r.forward_token(&mut rs, tok, &mut h, &mut norm, |_, _| {})
            .unwrap();
        r.logits(&norm, &mut want).unwrap();
        same_bits(
            &format!("prompt position {t}"),
            &got[t * nv..(t + 1) * nv],
            &want,
        );
    }
    let mut next = argmax(&want);
    for (i, l) in got_decode.iter().enumerate() {
        r.forward_token(&mut rs, next, &mut h, &mut norm, |_, _| {})
            .unwrap();
        r.logits(&norm, &mut want).unwrap();
        same_bits(&format!("decode step {i}"), l, &want);
        next = argmax(&want);
    }
    rustico_cpu::reference::set_threads(1);
}

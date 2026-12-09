//! `CpuBackend` driven layer by layer on a whole prompt at once (every token through layer 0,
//! then layer 1, ...) gives bit for bit the logits of the M2 reference run token by token.
//! Needs the model in `$RUSTICO_MODELS`.
#![cfg(feature = "golden")]

use std::path::Path;

use rustico_backend::Backend;
use rustico_cpu::CpuBackend;
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, MixerViews};

fn model() -> GgufModel {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

/// Logits of every position of `tokens` (`n × n_vocab`) through the backend ops.
fn backend_logits(m: &GgufModel, cfg: &ModelConfig, tokens: &[u32]) -> Vec<f32> {
    let b = CpuBackend::new();
    let v = qwen4exp::load(m, cfg).unwrap();
    let d = &v.dims;
    let (n, ne, w) = (tokens.len(), d.n_embd, d.hc.width());

    let tok_embd = b.prepare_matrix(&v.tok_embd).unwrap();
    let output = b.prepare_matrix(&v.output).unwrap();
    let head_mix = b.prepare_hc_mix(&d.hc, &v.head_mix).unwrap();
    let engram = v.engram.as_ref().map(|e| {
        let (il, p) = d.engram.as_ref().unwrap();
        (*il, p, b.prepare_engram(p, e).unwrap())
    });
    let mut engram_state = engram
        .as_ref()
        .map(|(_, p, _)| b.new_engram_state(p).unwrap());

    let mut x = b.alloc(n * ne).unwrap();
    let mut y = b.alloc(n * ne).unwrap();
    let mut res = b.alloc(n * w).unwrap();
    let mut inj = b.alloc(n * d.hc.count).unwrap();
    b.embed(&tok_embd, tokens, &mut x).unwrap();
    b.hc_init(&d.hc, &x, &mut res, n).unwrap();

    for (il, l) in v.layers.iter().enumerate() {
        if let (Some((el, p, ew)), Some(es)) = (&engram, &mut engram_state)
            && *el == il
        {
            b.engram(p, ew, tokens, es, &mut res).unwrap();
        }
        let attn_mix = b.prepare_hc_mix(&d.hc, &l.attn_mix).unwrap();
        b.hc_mix(&d.hc, &attn_mix, &res, &mut x, Some(&mut inj), n)
            .unwrap();
        match &l.mixer {
            MixerViews::Recurrent(wv) => {
                let wt = b.prepare_delta_net(&d.delta, wv).unwrap();
                let mut s = b.new_delta_net_state(&d.delta).unwrap();
                b.delta_net(&d.delta, &wt, &x, &mut s, &mut y, n).unwrap();
            }
            MixerViews::Sparse(ad, wv) => {
                let wt = b.prepare_attention(ad, wv).unwrap();
                let mut s = b.new_attention_state(ad).unwrap();
                b.sparse_attention(ad, &wt, &x, &mut s, &mut y, n).unwrap();
            }
        }
        b.hc_combine(&d.hc, &mut res, &y, &inj, n).unwrap();
        let ffn_mix = b.prepare_hc_mix(&d.hc, &l.ffn_mix).unwrap();
        b.hc_mix(&d.hc, &ffn_mix, &res, &mut x, Some(&mut inj), n)
            .unwrap();
        let moe = b.prepare_moe(&d.moe, &l.ffn).unwrap();
        b.moe_ffn(&d.moe, &moe, &x, &mut y, n).unwrap();
        b.hc_combine(&d.hc, &mut res, &y, &inj, n).unwrap();
    }
    b.hc_mix(&d.hc, &head_mix, &res, &mut x, None, n).unwrap();
    let mut logits = b.alloc(n * d.n_vocab).unwrap();
    b.matmul(&output, &x, &mut logits, n).unwrap();
    logits
}

#[test]
#[ignore = "needs the model in $RUSTICO_MODELS"]
fn batched_backend_equals_reference() {
    use rustico_cpu::reference::model::Model;
    // Some prompt tokens (from the greedy golden); the comparison needs no tokenizer.
    const TOKENS: [u32; 8] = [33075, 888, 279, 15217, 5388, 13, 561, 3841];
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();

    let got = backend_logits(&m, &cfg, &TOKENS);

    let mdl = Model::from_model(&m, &cfg).unwrap();
    let d = &mdl.dims;
    let mut st = mdl.new_state();
    let (mut h, mut norm) = (vec![0.0; d.hc.width()], vec![0.0; d.n_embd]);
    let mut want = vec![0.0f32; d.n_vocab];
    for (t, &tok) in TOKENS.iter().enumerate() {
        mdl.forward_token(&mut st, tok, &mut h, &mut norm, |_, _| {})
            .unwrap();
        mdl.logits(&norm, &mut want).unwrap();
        let g = &got[t * d.n_vocab..(t + 1) * d.n_vocab];
        let diff = g
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(diff, 0, "position {t}: {diff} logits differ");
    }
    rustico_cpu::reference::set_threads(1);
}

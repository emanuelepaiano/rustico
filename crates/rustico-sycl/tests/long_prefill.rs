//! The prefill kernels past the sparse attention's `top_k` on the real model: wikitext-2 is
//! prefilled in chunks of 512 up to 8192 tokens and the next 512 are scored in one more chunk, so
//! every scored logit comes from the prefill path. One process runs one set of kernels (chosen by
//! environment variables), so the comparison is across runs:
//!
//!     RUSTICO_SYCL_NO_PREFILL_XMX=1 RUSTICO_LOGITS_OUT=ref.bin cargo test … -- --ignored   # f32
//!     RUSTICO_LOGITS_REF=ref.bin cargo test … -- --ignored                                 # bf16
//!
//! It prints the perplexity and, against the reference, the top-1 agreement and the mean KL.
//! `RUSTICO_MODEL_A`: first .gguf file; `RUSTICO_WIKITEXT` as in `model_compare.rs`.
#![cfg(feature = "golden")]

use std::io::{Read, Write};
use std::path::Path;

use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model};
use rustico_sycl::SyclBackend;

const BATCH: usize = 512;
const DEPTH: usize = 8192;
/// Texts scored, and of each one row in `EVERY` (a row is the whole vocabulary).
const TEXTS: usize = 2;
const EVERY: usize = 4;

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

#[test]
#[ignore = "needs a model (RUSTICO_MODEL_A), wikitext-2 and a SYCL device with ~24 GB"]
fn long_prefill_logits() {
    let path = std::env::var("RUSTICO_MODEL_A").expect("RUSTICO_MODEL_A");
    let text = std::env::var("RUSTICO_WIKITEXT").unwrap_or_else(|_| {
        format!(
            "{}/.cache/rustico/data/wikitext-2-raw/wiki.test.raw",
            std::env::var("HOME").unwrap()
        )
    });
    let text = std::fs::read_to_string(text).unwrap();
    let m = GgufModel::open(Path::new(&path)).unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let tok = rustico_tokenizer::Tokenizer::from_gguf(m.header()).unwrap();
    let ids = tok.encode(&text, true, false);
    let v = qwen4exp::load(&m, &cfg).unwrap();
    let g = Model::new(SyclBackend::new(0).unwrap(), &v).unwrap();
    let nv = g.dims.n_vocab;
    let mut ws = g.workspace(BATCH).unwrap();
    let mut out = vec![0.0f32; BATCH * nv];

    let open = |k: &str| std::env::var(k).ok();
    let mut dst = open("RUSTICO_LOGITS_OUT").map(|p| std::fs::File::create(p).unwrap());
    let mut reference = open("RUSTICO_LOGITS_REF").map(|p| std::fs::File::open(p).unwrap());
    let (mut nll, mut kl, mut same, mut n) = (0f64, 0f64, 0usize, 0usize);
    let mut worst = 0f64;
    let span = DEPTH + BATCH;
    assert!(ids.len() > TEXTS * span, "text too short");
    for toks in ids.chunks(span + 1).take(TEXTS) {
        let mut st = g.new_state().unwrap();
        for part in toks[..DEPTH].chunks(BATCH) {
            g.forward(&mut st, &mut ws, part, Logits::None, &mut [])
                .unwrap();
        }
        g.forward(&mut st, &mut ws, &toks[DEPTH..span], Logits::All, &mut out)
            .unwrap();
        for i in (0..BATCH).step_by(EVERY) {
            let l = &out[i * nv..(i + 1) * nv];
            let mx = l.iter().fold(f32::MIN, |a, &x| a.max(x));
            let lse = mx + l.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
            let row: Vec<f32> = l.iter().map(|&x| x - lse).collect();
            nll -= row[toks[DEPTH + i + 1] as usize] as f64;
            n += 1;
            if let Some(f) = &mut dst {
                let b: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
                f.write_all(&b).unwrap();
            }
            if let Some(f) = &mut reference {
                let mut b = vec![0u8; 4 * nv];
                f.read_exact(&mut b).unwrap();
                let want: Vec<f32> = b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let d: f64 = want
                    .iter()
                    .zip(&row)
                    .map(|(&p, &q)| (p as f64).exp() * (p as f64 - q as f64))
                    .sum();
                kl += d;
                worst = worst.max(d);
                same += usize::from(argmax(&want) == argmax(&row));
            }
        }
    }
    println!(
        "{n} tokens at depth {DEPTH}: perplexity {:.4}",
        (nll / n as f64).exp()
    );
    if reference.is_some() {
        println!(
            "against the reference: top-1 {:.2}%, mean KL {:.6}, worst {worst:.4}",
            100.0 * same as f64 / n as f64,
            kl / n as f64
        );
    }
}

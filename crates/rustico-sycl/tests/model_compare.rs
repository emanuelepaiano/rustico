//! Two GGUF files of the same architecture scored on the same wikitext-2 text on the SYCL device:
//! the perplexity of each, the top-1 agreement and the mean KL(A ‖ B) between them. Used to judge a
//! new quantization (e.g. `rustico quantize --experts autoround`) against the one in use.
//!
//! `RUSTICO_MODEL_A` / `RUSTICO_MODEL_B`: first .gguf file of each; `RUSTICO_WIKITEXT`: `wiki.test.raw`
//! (default `~/.cache/rustico/data/wikitext-2-raw/`); `RUSTICO_PPL_CHUNKS`: chunks of 512 tokens, the
//! second half of each scored (default 8). Prints the results; asserts nothing: the tolerance is a
//! decision of the person comparing (docs/piano-xenithium.md, DQ-X4).
#![cfg(feature = "golden")]

use std::path::Path;
use std::time::Instant;

use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{self, Logits, Model};
use rustico_sycl::SyclBackend;

const CTX: usize = 512;
const BATCH: usize = 8;

fn argmax(l: &[f32]) -> usize {
    (0..l.len())
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
        .unwrap()
}

/// Log-softmax rows of the scored tokens (second half of each chunk) and the model's tokenization.
fn score(path: &str, text: &str, chunks: usize) -> (Vec<Vec<f32>>, Vec<u32>) {
    let m = GgufModel::open(Path::new(path)).unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let tok = rustico_tokenizer::Tokenizer::from_gguf(m.header()).unwrap();
    let ids = tok.encode(&text[..text.len().min(400_000)], true, false);
    assert!(ids.len() >= chunks * CTX, "text too short");
    let v = qwen4exp::load(&m, &cfg).unwrap();
    let g = Model::new(SyclBackend::new(0).unwrap(), &v).unwrap();
    let nv = g.dims.n_vocab;
    let mut rows = Vec::new();
    for c in 0..chunks {
        let toks = &ids[c * CTX..(c + 1) * CTX];
        let mut st = g.new_state().unwrap();
        let mut ws = g.workspace(BATCH).unwrap();
        let mut out = vec![0.0f32; BATCH * nv];
        for (b, part) in toks.chunks(BATCH).enumerate() {
            g.forward(
                &mut st,
                &mut ws,
                part,
                Logits::All,
                &mut out[..part.len() * nv],
            )
            .unwrap();
            for i in 0..part.len() {
                let at = b * BATCH + i;
                if at >= CTX / 2 && at + 1 < CTX {
                    let l = &out[i * nv..(i + 1) * nv];
                    let mx = l.iter().fold(f32::MIN, |a, &x| a.max(x));
                    let lse = mx + l.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
                    rows.push(l.iter().map(|&x| x - lse).collect());
                }
            }
        }
    }
    (rows, ids)
}

#[test]
#[ignore = "needs two models (RUSTICO_MODEL_A, RUSTICO_MODEL_B), wikitext-2 and a SYCL device with ~24 GB"]
fn two_models_on_wikitext() {
    if rustico_sycl::devices().is_empty() || rustico_sycl::is_stub() {
        eprintln!("no SYCL device: skipped");
        return;
    }
    let (a, b) = (
        std::env::var("RUSTICO_MODEL_A").expect("RUSTICO_MODEL_A"),
        std::env::var("RUSTICO_MODEL_B").expect("RUSTICO_MODEL_B"),
    );
    let path = std::env::var("RUSTICO_WIKITEXT").unwrap_or_else(|_| {
        format!(
            "{}/.cache/rustico/data/wikitext-2-raw/wiki.test.raw",
            std::env::var("HOME").unwrap()
        )
    });
    let chunks: usize = std::env::var("RUSTICO_PPL_CHUNKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let text = std::fs::read_to_string(&path).expect("wikitext");
    let t = Instant::now();
    let (ra, ids) = score(&a, &text, chunks);
    eprintln!("A scored in {:.0} s", t.elapsed().as_secs_f64());
    let (rb, ids_b) = score(&b, &text, chunks);
    eprintln!("B scored in {:.0} s", t.elapsed().as_secs_f64());
    assert_eq!(
        ids[..chunks * CTX],
        ids_b[..chunks * CTX],
        "tokenizations differ"
    );
    let mut targets = Vec::new();
    for c in 0..chunks {
        for at in CTX / 2..CTX - 1 {
            targets.push(ids[c * CTX + at + 1] as usize);
        }
    }
    assert_eq!(targets.len(), ra.len());
    let (mut nll_a, mut nll_b, mut kl, mut same) = (0f64, 0f64, 0f64, 0usize);
    for ((x, y), &t) in ra.iter().zip(&rb).zip(&targets) {
        nll_a -= x[t] as f64;
        nll_b -= y[t] as f64;
        kl += x
            .iter()
            .zip(y)
            .map(|(&p, &q)| (p as f64).exp() * (p as f64 - q as f64))
            .sum::<f64>();
        same += (argmax(x) == argmax(y)) as usize;
    }
    let n = targets.len() as f64;
    eprintln!(
        "{} tokens: perplexity A {:.4}, B {:.4} ({:+.2}%); same top-1 {:.1}%; mean KL(A‖B) {:.3e}",
        targets.len(),
        (nll_a / n).exp(),
        (nll_b / n).exp(),
        ((nll_b - nll_a) / n).exp_m1() * 100.0,
        same as f64 / n * 100.0,
        kl / n
    );
}

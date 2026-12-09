//! Perplexity of the reference graph on wikitext-2 against llama-perplexity (short configuration;
//! the ±1% check of APP.md §10 at 512 × 4 is in docs/bench/2026-12-09-perplexity.md).
#![cfg(feature = "golden")]

use rustico_cpu::reference::model::Model;
use rustico_engine::perplexity::{Nll, scored_positions};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;

const CTX: usize = 128;
const CHUNKS: usize = 4;
/// `llama-perplexity -c 128 --chunks 4 -b 128`, 2026-12-09: CPU (`-ngl 0 -ctk f32 -ctv f32 -fa off`)
/// and CUDA (`-ngl 999 -ot exps=CPU`).
const LLAMA_CPU: f64 = 5.4914;
const LLAMA_CUDA: f64 = 5.4229;

#[test]
#[ignore]
fn perplexity_matches_llama_cpp() {
    let home = std::env::var("HOME").unwrap();
    let wiki = std::env::var("RUSTICO_WIKITEXT")
        .unwrap_or_else(|_| format!("{home}/.cache/rustico/data/wikitext-2-raw/wiki.test.raw"));
    let text = std::fs::read_to_string(&wiki).unwrap_or_else(|e| panic!("{wiki}: {e}"));
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let m = GgufModel::open(format!(
        "{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    ))
    .unwrap();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let tok = rustico_tokenizer::Tokenizer::from_gguf(m.header()).unwrap();
    assert!(!tok.add_bos, "chunks would start with BOS");
    let mdl = Model::from_model(&m, &cfg).unwrap();
    let tokens = tok.encode(&text, true, false);

    let cores = std::thread::available_parallelism().unwrap().get();
    rustico_cpu::reference::set_threads(cores.div_ceil(CHUNKS));
    let parts: Vec<Nll> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..CHUNKS)
            .map(|c| {
                let (mdl, chunk) = (&mdl, &tokens[c * CTX..(c + 1) * CTX]);
                sc.spawn(move || {
                    let d = &mdl.dims;
                    let mut st = mdl.new_state();
                    let (mut h, mut norm) = (vec![0.0; d.hc.width()], vec![0.0; d.n_embd]);
                    let mut logits = vec![0.0f32; d.n_vocab];
                    let mut nll = Nll::default();
                    for (p, &t) in chunk.iter().enumerate() {
                        mdl.forward_token(&mut st, t, &mut h, &mut norm, |_, _| {})
                            .unwrap();
                        if scored_positions(CTX).contains(&p) {
                            mdl.logits(&norm, &mut logits).unwrap();
                            nll.add(&logits, chunk[p + 1]);
                        }
                    }
                    nll
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    rustico_cpu::reference::set_threads(1);
    let mut total = Nll::default();
    parts.iter().for_each(|n| total.merge(n));
    let ppl = total.ppl();
    let dev = ppl / LLAMA_CPU - 1.0;
    let dev_cuda = LLAMA_CUDA / LLAMA_CPU - 1.0;
    eprintln!(
        "PPL {ppl:.4} +/- {:.4} ({} tokens): {:+.2}% vs llama.cpp CPU {LLAMA_CPU}; llama.cpp CUDA {:+.2}%",
        total.ppl_err(),
        total.count,
        100.0 * dev,
        100.0 * dev_cuda
    );
    // APP.md §10: ±1%, or (D-017) within twice the spread of llama.cpp's own CUDA backend.
    assert!(
        dev.abs() <= 0.01_f64.max(2.0 * dev_cuda.abs()),
        "{:+.2}%",
        100.0 * dev
    );
}

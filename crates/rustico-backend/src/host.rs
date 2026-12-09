//! Host-side logic shared by every backend: the discrete choices of the blocks (expert routing,
//! sparse-attention block selection, Engram hashing). They run on the CPU in every backend, so
//! all backends make the same choices; the f32 reference re-exports them.
//!
//! Ports of llama.cpp (MIT, commit 5c28615b8): see the reference modules of `rustico-cpu`
//! (`moe`, `qsa`, `engram`) for the provenance of each function.

use crate::blocks::{EngramParams, MoeDims, QsaDims};

/// Smallest normal f16: ggml's floor for the expert weight sum.
pub const WEIGHT_SUM_MIN: f32 = 1.0 / 16384.0;

/// Softmax as ggml computes it: `exp(x − max)`, sum in f64, then times `1/sum`.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let e: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect();
    let inv = (1.0 / e.iter().map(|&v| v as f64).sum::<f64>()) as f32;
    e.iter().map(|&v| v * inv).collect()
}

/// The `n_used` experts with the highest probability (decreasing) and their normalized weights.
pub fn route(d: &MoeDims, probs: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order.truncate(d.n_used);
    let sel: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    let sum = (sel.iter().map(|&v| v as f64).sum::<f64>() as f32).max(WEIGHT_SUM_MIN);
    (order, sel.iter().map(|&v| v / sum).collect())
}

/// Positions attended by the token at `pos`, given the scores of its visible blocks:
/// the best `top_k / kpool` blocks (lower index first on ties), then the tail.
pub fn select_positions(d: &QsaDims, pos: usize, scores: &[f32]) -> Vec<usize> {
    let n_top = (d.top_k / d.kpool).min(scores.len());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut cells: Vec<usize> = order[..n_top]
        .iter()
        .flat_map(|&b| b * d.kpool..(b + 1) * d.kpool)
        .collect();
    let n_tail = (pos + 1) % d.kpool;
    cells.extend((0..n_tail).map(|k| pos - k));
    cells
}

/// Table rows of token `tok` with predecessors `prev` (most recent first, `None` if missing).
pub fn hash_rows(p: &EngramParams, tok: u32, prev: &[Option<u32>]) -> Vec<u32> {
    let mut ctx = vec![tok as u64; p.ngram_size];
    let mut cut = false;
    for s in 1..p.ngram_size {
        let t = if cut { None } else { prev[s - 1] };
        cut = cut || t.is_none_or(|t| t == p.eos);
        ctx[s] = if cut { p.eos } else { t.unwrap() } as u64;
    }
    let mut rows = Vec::with_capacity(p.n_heads());
    for n in 2..=p.ngram_size {
        let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
        }
        for g in 0..p.heads_per_ngram {
            let h = (n - 2) * p.heads_per_ngram + g;
            rows.push((mixed % p.vocab_sizes[h] as u64) as u32 + p.offsets[h]);
        }
    }
    rows
}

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

/// The `k` best of `row` as `(index, value)`, best first; ties go to the lower index.
pub fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    if k == 0 {
        return top;
    }
    for (i, &x) in row.iter().enumerate() {
        if top.len() == k && x <= top[k - 1].1 {
            continue;
        }
        let at = top.partition_point(|&(_, v)| v >= x);
        top.insert(at, (i as u32, x));
        top.truncate(k);
    }
    top
}

/// The `k` best of candidate pairs `(index, value)` gathered from parts of one row (each part's own
/// best, in any order), as [`top_k`] of the whole row orders them: value first, then the lower
/// index. Pairs with index `u32::MAX` are padding.
pub fn merge_top_k(cands: &mut Vec<(u32, f32)>, k: usize) {
    cands.retain(|&(i, _)| i != u32::MAX);
    cands.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    cands.truncate(k);
}

#[cfg(test)]
mod topk_tests {
    use super::{merge_top_k, top_k};

    /// The best of each strided part, merged, give the row's own top-k (ties to the lower index).
    #[test]
    fn merged_parts_give_the_row_top_k() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for (cols, parts, k) in [
            (1000, 7, 16),
            (37, 64, 5),
            (5, 3, 8),
            (4096, 512, 32),
            (300, 1, 1),
        ] {
            // few distinct values: many ties
            let row: Vec<f32> = (0..cols)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s % 23) as f32 - 11.0
                })
                .collect();
            let mut cands = Vec::new();
            for p in 0..parts {
                let part: Vec<f32> = (p..cols).step_by(parts).map(|i| row[i]).collect();
                let mut t: Vec<(u32, f32)> = top_k(&part, k)
                    .into_iter()
                    .map(|(i, v)| ((p + i as usize * parts) as u32, v))
                    .collect();
                t.resize(k, (u32::MAX, f32::MIN));
                cands.extend(t);
            }
            merge_top_k(&mut cands, k);
            assert_eq!(
                cands,
                top_k(&row, k),
                "{cols} columns, {parts} parts, k {k}"
            );
        }
    }
}

//! Qwen Sparse Attention (QSA) layer of `qwen4exp`, one token at a time.
//!
//! Port of `build_layer_attn`, `build_qsa_sel` and `build_attn_qsa` (llama.cpp
//! `src/models/qwen4exp.cpp`), with the k-pool bookkeeping of `llama-memory-hybrid-idx.cpp` and
//! the CPU `lightning_indexer` op; llama.cpp MIT, commit 5c28615b8. For a token at position `p`:
//! 1. `[q | gate] = W_q·x` per head; q and `k = W_k·x` get a per-head RMSNorm and IMRoPE,
//!    `v = W_v·x`; k and v go to the cache.
//! 2. Indexer: the raw key `W_ik·x` is cached; when `p` completes a block of `kpool` positions,
//!    the block gets a pooled key: mean of its raw keys, RMSNorm, RoPE at the block's first
//!    position. The query `W_iq·x` (`n_idx_head` heads) gets RMSNorm and RoPE at `p`.
//! 3. A block is visible when it ends at or before `p`; its score is
//!    `Σ_h relu(q_h · k_pool) / √idx_dim`. The `top_k / kpool` best visible blocks are kept,
//!    plus the tail: the last `(p + 1) % kpool` positions (the token's own incomplete block).
//! 4. GQA softmax attention over the kept positions (head `h` reads KV head
//!    `h / (n_head / n_head_kv)`), output times σ(gate), then `W_o`.
//!
//! Below `top_k + kpool − 1` positions every block is kept and this is dense causal attention.
//! Ties in the block scores (all heads ≤ 0 give exactly 0) are broken by the lower block index;
//! ggml uses `std::partial_sort`, which leaves ties unspecified.

use super::{Matrix, Rope, WeightError, rms_norm, rms_norm_groups, sigmoid};

#[derive(Clone, Copy, Debug)]
pub struct QsaDims {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope: Rope,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    /// Positions per pooled block (`compress_ratio`).
    pub kpool: usize,
    /// Positions selected per query, in blocks of `kpool`.
    pub top_k: usize,
}

impl QsaDims {
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
}

pub struct QsaWeights<'a> {
    /// `[n_embd] → [n_head · 2 · head_dim]`: per head, query then gate.
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub o: Matrix<'a>,
    pub idx_q: Matrix<'a>,
    pub idx_k: Matrix<'a>,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
}

impl<'a> QsaWeights<'a> {
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        il: usize,
        d: &QsaDims,
    ) -> Result<Self, WeightError> {
        let t = |n: &str| Matrix::from_model(m, &format!("blk.{il}.{n}"));
        let v = |n: &str| t(n)?.to_f32();
        let w = Self {
            q: t("attn_q.weight")?,
            k: t("attn_k.weight")?,
            v: t("attn_v.weight")?,
            q_norm: v("attn_q_norm.weight")?,
            k_norm: v("attn_k_norm.weight")?,
            o: t("attn_output.weight")?,
            idx_q: t("indexer.q_proj.weight")?,
            idx_k: t("indexer.k_proj.weight")?,
            idx_q_norm: v("indexer.q_norm.weight")?,
            idx_k_norm: v("indexer.k_norm.weight")?,
        };
        let ok = w.q.rows == 2 * d.q_dim()
            && w.k.rows == d.kv_dim()
            && w.v.rows == d.kv_dim()
            && w.q_norm.len() == d.head_dim
            && w.k_norm.len() == d.head_dim
            && w.o.cols == d.q_dim()
            && w.idx_q.rows == d.idx_n_head * d.idx_head_dim
            && w.idx_k.rows == d.idx_head_dim
            && w.idx_q_norm.len() == d.idx_head_dim
            && w.idx_k_norm.len() == d.idx_head_dim;
        if !ok {
            return Err(WeightError::Shape {
                name: format!("blk.{il}.attn_*/indexer.*"),
                msg: format!("does not match {d:?}"),
            });
        }
        Ok(w)
    }
}

/// Per-layer cache of one sequence, indexed by position.
#[derive(Clone, Debug, Default)]
pub struct QsaCache {
    /// Normalized, rotated keys: `len × kv_dim`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Raw indexer keys: `len × idx_head_dim`.
    pub idx_k_raw: Vec<f32>,
    /// One pooled key per complete block: `n_blocks × idx_head_dim`.
    pub pooled: Vec<f32>,
    pub len: usize,
}

/// Pooled key of the block made of `raw` (`kpool × idx_head_dim`) starting at `pos0`.
pub fn pool_key(d: &QsaDims, raw: &[f32], norm: &[f32], pos0: i32, out: &mut [f32]) {
    let n = d.idx_head_dim;
    // ggml adds the members in order, then scales.
    let mut sum = raw[..n].to_vec();
    for m in 1..d.kpool {
        for (s, &r) in sum.iter_mut().zip(&raw[m * n..(m + 1) * n]) {
            *s += r;
        }
    }
    let inv = 1.0 / d.kpool as f32;
    for s in &mut sum {
        *s *= inv;
    }
    rms_norm(&sum, Some(norm), d.eps, out);
    let mut c = Vec::new();
    d.rope.cache([pos0; 4], &mut c);
    d.rope.apply(out, n, &c);
}

/// Block scores for an indexer query (`idx_n_head × idx_head_dim`, normalized and rotated)
/// against `n_visible` pooled keys.
pub fn block_scores(d: &QsaDims, q: &[f32], pooled: &[f32], n_visible: usize) -> Vec<f32> {
    let n = d.idx_head_dim;
    let w = 1.0 / (n as f32).sqrt();
    (0..n_visible)
        .map(|b| {
            let k = &pooled[b * n..(b + 1) * n];
            let mut score = 0.0f32;
            for h in 0..d.idx_n_head {
                let qk: f32 = q[h * n..(h + 1) * n]
                    .iter()
                    .zip(k)
                    .map(|(a, b)| a * b)
                    .sum();
                score += qk.max(0.0) * w;
            }
            score
        })
        .collect()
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

/// Softmax attention of `q` (`n_head × head_dim`, rotated) over the cached positions `cells`.
pub fn attend(d: &QsaDims, q: &[f32], cache: &QsaCache, cells: &[usize], out: &mut [f32]) {
    let hd = d.head_dim;
    let kvd = d.kv_dim();
    let group = d.n_head / d.n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut logits = vec![0.0f32; cells.len()];
    for h in 0..d.n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        for (l, &c) in logits.iter_mut().zip(cells) {
            let k = &cache.k[c * kvd + kvh * hd..][..hd];
            *l = qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mut sum = 0.0f64;
        for l in &mut logits {
            *l = (*l - max).exp();
            sum += *l as f64;
        }
        let oh = &mut out[h * hd..(h + 1) * hd];
        oh.fill(0.0);
        for (&p, &c) in logits.iter().zip(cells) {
            let v = &cache.v[c * kvd + kvh * hd..][..hd];
            for (o, &vv) in oh.iter_mut().zip(v) {
                *o += p * vv;
            }
        }
        let inv = (1.0 / sum) as f32;
        for o in oh {
            *o *= inv;
        }
    }
}

/// Whole layer for the token at position `cache.len`: `x` → `y` (`n_embd`), appending to `cache`.
pub fn forward_token(
    d: &QsaDims,
    w: &QsaWeights,
    x: &[f32],
    cache: &mut QsaCache,
    y: &mut [f32],
) -> Result<(), WeightError> {
    let (hd, pos) = (d.head_dim, cache.len);
    let p = pos as i32;
    let mut rc = Vec::new();
    d.rope.cache([p, p, p, 0], &mut rc);

    let mut qg = vec![0.0; w.q.rows];
    w.q.matvec(x, &mut qg)?;
    let mut q = vec![0.0; d.q_dim()];
    let mut gate = vec![0.0; d.q_dim()];
    for h in 0..d.n_head {
        let src = &qg[h * 2 * hd..(h + 1) * 2 * hd];
        rms_norm(
            &src[..hd],
            Some(&w.q_norm),
            d.eps,
            &mut q[h * hd..(h + 1) * hd],
        );
        gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
    }
    d.rope.apply(&mut q, hd, &rc);

    let mut kr = vec![0.0; d.kv_dim()];
    w.k.matvec(x, &mut kr)?;
    let mut k = vec![0.0; d.kv_dim()];
    rms_norm_groups(&kr, &w.k_norm, hd, d.eps, &mut k);
    d.rope.apply(&mut k, hd, &rc);
    let mut v = vec![0.0; d.kv_dim()];
    w.v.matvec(x, &mut v)?;
    cache.k.extend_from_slice(&k);
    cache.v.extend_from_slice(&v);

    let ihd = d.idx_head_dim;
    let mut raw = vec![0.0; ihd];
    w.idx_k.matvec(x, &mut raw)?;
    cache.idx_k_raw.extend_from_slice(&raw);
    cache.len += 1;
    if cache.len % d.kpool == 0 {
        let start = cache.len - d.kpool;
        let mut pk = vec![0.0; ihd];
        pool_key(
            d,
            &cache.idx_k_raw[start * ihd..],
            &w.idx_k_norm,
            start as i32,
            &mut pk,
        );
        cache.pooled.extend_from_slice(&pk);
    }

    let mut iq = vec![0.0; w.idx_q.rows];
    w.idx_q.matvec(x, &mut iq)?;
    let iqr = iq.clone();
    rms_norm_groups(&iqr, &w.idx_q_norm, ihd, d.eps, &mut iq);
    d.rope.apply(&mut iq, ihd, &rc);

    let n_visible = (pos + 1) / d.kpool;
    let scores = block_scores(d, &iq, &cache.pooled, n_visible);
    let cells = select_positions(d, pos, &scores);

    let mut o = vec![0.0; d.q_dim()];
    attend(d, &q, cache, &cells, &mut o);
    for (o, &g) in o.iter_mut().zip(&gate) {
        *o *= sigmoid(g);
    }
    w.o.matvec(&o, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> QsaDims {
        QsaDims {
            n_head: 2,
            n_head_kv: 1,
            head_dim: 2,
            eps: 1e-6,
            rope: Rope {
                n_dims: 2,
                freq_base: 10000.0,
                sections: [0; 4],
                interleaved: false,
            },
            idx_n_head: 1,
            idx_head_dim: 2,
            kpool: 4,
            top_k: 8,
        }
    }

    #[test]
    fn selection_keeps_best_blocks_and_tail() {
        let d = dims();
        // Position 13: blocks 0..2 visible (block 3 = 12..15 incomplete), tail = 12, 13.
        let cells = select_positions(&d, 13, &[0.5, 2.0, 1.0]);
        assert_eq!(cells, [4, 5, 6, 7, 8, 9, 10, 11, 13, 12]);
        // Ties: lower block first.
        let cells = select_positions(&d, 15, &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(cells, [0, 1, 2, 3, 4, 5, 6, 7]);
        // Few blocks: all kept, dense causal.
        let mut c = select_positions(&d, 6, &[0.0]);
        c.sort();
        assert_eq!(c, (0..=6).collect::<Vec<_>>());
    }

    #[test]
    fn attention_is_weighted_average() {
        let d = dims();
        let cache = QsaCache {
            k: vec![1.0, 0.0, 1.0, 0.0],
            v: vec![2.0, 4.0, 6.0, 8.0],
            len: 2,
            ..Default::default()
        };
        let mut out = [0.0; 4];
        // equal logits → plain mean of the two values, for both query heads (one KV head)
        attend(&d, &[1.0, 0.0, 0.0, 1.0], &cache, &[0, 1], &mut out);
        assert_eq!(out, [4.0, 6.0, 4.0, 6.0]);
    }

    #[test]
    fn scores_rectify_each_head() {
        let mut d = dims();
        d.idx_n_head = 2;
        let s = block_scores(&d, &[1.0, 0.0, -1.0, 0.0], &[2.0, 0.0], 1);
        // head 0: 2, head 1: -2 → 0; times 1/√2
        assert!((s[0] - 2.0 / 2f32.sqrt()).abs() < 1e-6);
    }
}

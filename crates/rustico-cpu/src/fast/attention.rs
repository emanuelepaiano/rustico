//! Sparse attention of [`super::FastCpuBackend`] (`reference::qsa` describes the block).

use rustico_backend::blocks::{QsaDims, QsaViews};

use super::matrix::{Activations, FastMatrix, each, each_chunk};
use super::vector;
use crate::kernels::experts::Out;
use crate::kernels::float;
use crate::reference::qsa::{QsaCache, pool_key, select_positions};
use crate::reference::{RopeExt, WeightError};
use crate::threads::ThreadPool;

pub struct FastAttention<'m> {
    q: FastMatrix<'m>,
    k: FastMatrix<'m>,
    v: FastMatrix<'m>,
    o: FastMatrix<'m>,
    idx_q: FastMatrix<'m>,
    idx_k: FastMatrix<'m>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

/// RMSNorm of consecutive groups of `group` values, the weight spanning one group or all.
fn norm_groups(x: &[f32], w: &[f32], group: usize, eps: f32, y: &mut [f32]) {
    for (g, (x, y)) in x.chunks(group).zip(y.chunks_mut(group)).enumerate() {
        let w = if w.len() == group {
            w
        } else {
            &w[g * group..(g + 1) * group]
        };
        float::rms_norm(x, Some(w), eps, y);
    }
}

impl<'m> FastAttention<'m> {
    pub(super) fn new(v: &QsaViews<'m>) -> Result<Self, WeightError> {
        Ok(Self {
            q: FastMatrix::new(&v.q)?,
            k: FastMatrix::new(&v.k)?,
            v: FastMatrix::new(&v.v)?,
            o: FastMatrix::new(&v.o)?,
            idx_q: FastMatrix::new(&v.idx_q)?,
            idx_k: FastMatrix::new(&v.idx_k)?,
            q_norm: vector(&v.q_norm)?,
            k_norm: vector(&v.k_norm)?,
            idx_q_norm: vector(&v.idx_q_norm)?,
            idx_k_norm: vector(&v.idx_k_norm)?,
        })
    }

    pub(super) fn cols(&self) -> usize {
        self.q.cols()
    }

    pub(super) fn rows(&self) -> usize {
        self.o.rows()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        pool: &ThreadPool,
        acts: &mut Activations,
        d: &QsaDims,
        x: &[f32],
        cache: &mut QsaCache,
        y: &mut [f32],
        n: usize,
    ) -> Result<(), WeightError> {
        let (hd, ihd, qd, kvd) = (d.head_dim, d.idx_head_dim, d.q_dim(), d.kv_dim());
        let first = cache.len;
        let mut mul = |w: &FastMatrix<'_>| -> Result<Vec<f32>, WeightError> {
            let mut y = vec![0f32; n * w.rows()];
            w.mul(pool, acts, x, &mut y, n)?;
            Ok(y)
        };
        let (qg, kr, v) = (mul(&self.q)?, mul(&self.k)?, mul(&self.v)?);
        let (raw, iqr) = (mul(&self.idx_k)?, mul(&self.idx_q)?);
        let ropes: Vec<Vec<(f32, f32)>> = (first..first + n)
            .map(|p| {
                let mut c = Vec::new();
                d.rope.cache([p as i32, p as i32, p as i32, 0], &mut c);
                c
            })
            .collect();

        // Keys, values and pooled indexer keys of all the tokens go to the cache first: a token
        // only looks at the positions and at the blocks that end before its own.
        cache.k.resize((first + n) * kvd, 0.0);
        each_chunk(pool, &mut cache.k[first * kvd..], kvd, &|t, k| {
            norm_groups(&kr[t * kvd..(t + 1) * kvd], &self.k_norm, hd, d.eps, k);
            d.rope.apply(k, hd, &ropes[t]);
        });
        cache.v.extend_from_slice(&v);
        cache.idx_k_raw.extend_from_slice(&raw);
        cache.len = first + n;
        for b in first / d.kpool..cache.len / d.kpool {
            let at = cache.pooled.len();
            cache.pooled.resize(at + ihd, 0.0);
            let start = b * d.kpool;
            pool_key(
                d,
                &cache.idx_k_raw[start * ihd..],
                &self.idx_k_norm,
                start as i32,
                &mut cache.pooled[at..],
            );
        }

        // Positions each token attends to.
        let cache = &*cache;
        let mut cells: Vec<Vec<usize>> = vec![Vec::new(); n];
        let ni = self.idx_q.rows();
        let w = 1.0 / (ihd as f32).sqrt();
        each_chunk(pool, &mut cells, 1, &|t, cells| {
            let pos = first + t;
            let mut iq = vec![0f32; ni];
            norm_groups(
                &iqr[t * ni..(t + 1) * ni],
                &self.idx_q_norm,
                ihd,
                d.eps,
                &mut iq,
            );
            d.rope.apply(&mut iq, ihd, &ropes[t]);
            let blocks = (pos + 1) / d.kpool;
            let scores: Vec<f32> = cache.pooled[..blocks * ihd]
                .chunks(ihd)
                .map(|k| {
                    iq.chunks(ihd)
                        .map(|q| float::dot(q, k).max(0.0) * w)
                        .sum::<f32>()
                })
                .collect();
            cells[0] = select_positions(d, pos, &scores);
        });

        let mut o = vec![0f32; n * qd];
        let out = Out(o.as_mut_ptr());
        each(pool, n * d.n_head, &|i| {
            let (t, h) = (i / d.n_head, i % d.n_head);
            let src = &qg[t * 2 * qd + h * 2 * hd..][..2 * hd];
            let mut q = vec![0f32; hd];
            float::rms_norm(&src[..hd], Some(&self.q_norm), d.eps, &mut q);
            d.rope.apply(&mut q, hd, &ropes[t]);
            // SAFETY: head `h` of token `t` is written here only; `o` has `n × qd` values.
            let o = unsafe { std::slice::from_raw_parts_mut(out.at(t * qd + h * hd), hd) };
            attend(d, &q, h, cache, &cells[t], o);
            float::gate(o, &src[hd..]);
        });
        self.o.mul(pool, acts, &o, y, n)
    }
}

/// Softmax attention of head `h` over the positions `cells`.
fn attend(d: &QsaDims, q: &[f32], h: usize, cache: &QsaCache, cells: &[usize], out: &mut [f32]) {
    let (hd, kvd) = (d.head_dim, d.kv_dim());
    let kvh = h / (d.n_head / d.n_head_kv);
    let scale = 1.0 / (hd as f32).sqrt();
    let at = |c: usize| c * kvd + kvh * hd..c * kvd + (kvh + 1) * hd;
    let mut p: Vec<f32> = cells
        .iter()
        .map(|&c| float::dot(q, &cache.k[at(c)]) * scale)
        .collect();
    let max = float::max(&p);
    p.iter_mut().for_each(|v| *v -= max);
    float::exp(&mut p);
    let sum: f64 = p.iter().map(|&v| v as f64).sum();
    out.fill(0.0);
    for (&p, &c) in p.iter().zip(cells) {
        float::axpy(p, &cache.v[at(c)], out);
    }
    let inv = (1.0 / sum) as f32;
    out.iter_mut().for_each(|o| *o *= inv);
}

//! The DFlash 2 block drafter, f32 reference on the CPU (the arithmetic of
//! [`rustico_model::dflash`]).
//!
//! Semantics ported from B-Line (`src/arch/common/dflash.cpp` `DFlash::submit`,
//! `src/kernels/drafter/dflash.cpp` `df_conv_ref`, `df_attn_ref`, `df_select_ref`; Apache-2.0,
//! Copyright 2026 nxtlvltech, from Niluthon's Xenithium), in f32 without B-Line's bf16 rounding
//! points. For a block of `B` rows at positions `s .. s + B` (row 0 = the anchor, rows 1.. = the
//! mask token):
//!
//! - context of a verified position `p`: `T = rms(fc · F_p, hidden_norm)`; per layer
//!   `K = rope_p(k_norm(W_k T))`, `V = W_v T` (no convolution);
//! - `res = embed(ids)` (the target's table); per layer, with `+=` the residual add:
//!   `xn = rms(res, attn_norm)`, `dyn = attn_conv_proj · xn`, `xc = conv₀(xn)`; q / k / v of
//!   `xc`, per-head RMSNorm of q and k, NeoX rotary at `s + j`; attention of row `j` over the
//!   context keys at `(s + j − window, s)` and the block keys `0 ..= j` (causal); `res +=
//!   conv₁(W_o · attn)`; then the same around the SwiGLU MLP with `ffn_*`;
//! - `conv_side(x)[t][c] = k₀ · x[t][c] + k₁ · x[t − 1][c]` with
//!   `k_o = base[side][o][c] + dyn[t][side, o, c / group]` and `x[−1] = 0` (the block's first
//!   row); side 0 on the sublayer's input, side 1 on its output, both with the kernels
//!   projected from the normed input;
//! - `h = rms(res, output_norm)`; the target's head gives the logits of rows `1 ..`; per row the
//!   `top_k` best (ties: the lower id), scored `logit(b) + Σ_r P[pred][r] · hp_j[r] · S[b][r]`
//!   with `hp = selector.proj · h` and `pred` the anchor, then the previous pick; the best
//!   score (ties: the better logit) is the draft.

use std::any::Any;
use std::sync::Mutex;

use rustico_backend::{Backend, QTensor};
use rustico_model::dflash::{DFlashConfig, DFlashViews};
use rustico_spec::block::{BlockDrafter, Draft, DraftContext, DraftError, DraftTarget};

use super::{Matrix, WeightError, rms_norm, silu, threads};
use crate::threads::{ThreadPool, part};

/// Where the drafter's matrices live and how `y = W x` runs on them (`x`, `y` on the host).
pub trait DraftDevice<'a> {
    type Mat;
    fn prepare(&self, t: &QTensor<'a>) -> Result<Self::Mat, DraftError>;
    /// `ys[i][r] = ws[i] · x[r]` for `rows` rows (`x`: `rows × cols`, `ys[i]`: `rows × ws[i].rows`):
    /// products sharing their input.
    fn matmul_many(
        &self,
        ws: &[&Self::Mat],
        x: &[f32],
        rows: usize,
        ys: &mut [&mut [f32]],
    ) -> Result<(), DraftError>;

    /// `y[r] = W · x[r]` for `rows` rows.
    fn matmul(
        &self,
        w: &Self::Mat,
        x: &[f32],
        rows: usize,
        y: &mut [f32],
    ) -> Result<(), DraftError> {
        self.matmul_many(&[w], x, rows, &mut [y])
    }
}

/// The f32 reference: matrices read from the mapping, products by [`matmul`].
pub struct Host;

impl<'a> DraftDevice<'a> for Host {
    type Mat = Matrix<'a>;

    fn prepare(&self, t: &QTensor<'a>) -> Result<Matrix<'a>, DraftError> {
        Matrix::from_view(t).map_err(werr)
    }

    fn matmul_many(
        &self,
        ws: &[&Matrix<'a>],
        x: &[f32],
        rows: usize,
        ys: &mut [&mut [f32]],
    ) -> Result<(), DraftError> {
        for (w, y) in ws.iter().zip(ys.iter_mut()) {
            matmul(w, x, rows, y).map_err(werr)?;
        }
        Ok(())
    }
}

/// Matrices prepared by a [`Backend`] (on its device): a group of products uploads `x` once,
/// queues every [`Backend::matmul`], then downloads each `y`. Everything else of the pass (norms,
/// convolutions, attention over at most a block of rows, the selector) stays on the host.
pub struct OnBackend<B: Backend> {
    pub backend: B,
    /// Input and output buffers, grown on demand.
    bufs: Mutex<Bufs<B::Buffer>>,
}

/// A group's input and outputs, each with its size in f32.
struct Bufs<T> {
    x: Option<(T, usize)>,
    ys: Vec<Option<(T, usize)>>,
}

impl<B: Backend> OnBackend<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            bufs: Mutex::new(Bufs {
                x: None,
                ys: Vec::new(),
            }),
        }
    }
}

fn berr<E: std::fmt::Display>(e: E) -> DraftError {
    DraftError(format!("drafter device: {e}"))
}

/// `slot` holding at least `len` f32 (power-of-two sizes: few reallocations).
fn ensure<B: Backend>(
    b: &B,
    slot: &mut Option<(B::Buffer, usize)>,
    len: usize,
) -> Result<(), DraftError> {
    if slot.as_ref().is_none_or(|(_, n)| *n < len) {
        let n = len.next_power_of_two();
        *slot = Some((b.alloc(n).map_err(berr)?, n));
    }
    Ok(())
}

impl<'a, B: Backend + 'a> DraftDevice<'a> for OnBackend<B> {
    type Mat = B::Matrix<'a>;

    fn prepare(&self, t: &QTensor<'a>) -> Result<B::Matrix<'a>, DraftError> {
        self.backend.prepare_matrix(t).map_err(berr)
    }

    fn matmul_many(
        &self,
        ws: &[&B::Matrix<'a>],
        x: &[f32],
        rows: usize,
        ys: &mut [&mut [f32]],
    ) -> Result<(), DraftError> {
        if rows == 0 || ws.is_empty() {
            return Ok(());
        }
        let b = &self.backend;
        let mut g = self.bufs.lock().map_err(berr)?;
        let Bufs { x: xs, ys: yb } = &mut *g;
        ensure(b, xs, x.len())?;
        let (xb, _) = xs.as_mut().expect("drafter input");
        b.upload(x, xb).map_err(berr)?;
        if yb.len() < ws.len() {
            yb.resize_with(ws.len(), || None);
        }
        for ((w, y), slot) in ws.iter().zip(ys.iter()).zip(yb.iter_mut()) {
            ensure(b, slot, y.len())?;
            let (yd, _) = slot.as_mut().expect("drafter output");
            b.matmul(w, xb, yd, rows).map_err(berr)?;
        }
        for (y, slot) in ys.iter_mut().zip(yb.iter()) {
            let (yd, _) = slot.as_ref().expect("drafter output");
            b.download(yd, y).map_err(berr)?;
        }
        Ok(())
    }
}

/// The drafter's weights (borrowed from the GGUF mapping; vectors as f32; matrices on `D`, the
/// selector's codebooks read row by row on the host).
pub struct DFlash<'a, D: DraftDevice<'a> = Host> {
    pub cfg: DFlashConfig,
    dev: D,
    fc: D::Mat,
    hidden_norm: Vec<f32>,
    output_norm: Vec<f32>,
    sel_proj: D::Mat,
    pred_cb: Matrix<'a>,
    succ_cb: Matrix<'a>,
    layers: Vec<Layer<D::Mat>>,
    /// `inv_freq[i] = θ^(−2i / head_dim)`.
    inv_freq: Vec<f64>,
    /// Workers of the attention and of the selector's top-k (unpinned, at most 8).
    pool: ThreadPool,
}

struct Layer<M> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q: M,
    k: M,
    v: M,
    o: M,
    gate: M,
    up: M,
    down: M,
    attn_proj: M,
    attn_base: Vec<f32>,
    ffn_proj: M,
    ffn_base: Vec<f32>,
}

/// Context keys and values of one sequence: the verified positions `start .. next`, at most
/// about two windows (older rows are never read).
pub struct Context {
    start: usize,
    next: usize,
    /// Per layer, `[row][kv_heads × head_dim]`.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Context {
    /// Positions held: `start .. next`.
    pub fn span(&self) -> (usize, usize) {
        (self.start, self.next)
    }

    fn clear_at(&mut self, pos: usize) {
        self.start = pos;
        self.next = pos;
        self.k.iter_mut().for_each(Vec::clear);
        self.v.iter_mut().for_each(Vec::clear);
    }

    /// Drops the positions at or after `pos`.
    fn truncate(&mut self, pos: usize, kv: usize) {
        if pos <= self.start {
            self.clear_at(pos);
        } else if pos < self.next {
            let rows = pos - self.start;
            self.k.iter_mut().for_each(|k| k.truncate(rows * kv));
            self.v.iter_mut().for_each(|v| v.truncate(rows * kv));
            self.next = pos;
        }
    }
}

/// What a pass computed, beyond the drafts (for tests).
pub struct PassOut {
    pub drafts: Vec<u32>,
    /// `rows × hidden`: the normed final hidden of the block rows.
    pub hidden: Vec<f32>,
    /// Per draft row (1 ..): the `top_k` candidates `(token, logit, score)`, best logit first.
    pub candidates: Vec<Vec<(u32, f32, f32)>>,
}

fn werr(e: WeightError) -> DraftError {
    DraftError(e.to_string())
}

/// `y[r] = W · x[r]` for `rows` rows (`x`: `rows × cols`, `y`: `rows × W.rows`): each weight
/// row is decoded once for every input row; output rows split over the threads.
pub fn matmul(w: &Matrix, x: &[f32], rows: usize, y: &mut [f32]) -> Result<(), WeightError> {
    let (n, k) = (w.rows, w.cols);
    assert_eq!(x.len(), rows * k);
    assert_eq!(y.len(), rows * n);
    if rows == 0 {
        return Ok(());
    }
    // output rows [lo, hi) into a column block of `y`, written by one thread
    let work = |lo: usize, hi: usize, out: &mut [f32]| -> Result<(), WeightError> {
        let mut wr = vec![0.0f32; k];
        for o in lo..hi {
            w.row(o, &mut wr)?;
            for r in 0..rows {
                let xr = &x[r * k..(r + 1) * k];
                out[r * (hi - lo) + o - lo] = dot(&wr, xr);
            }
        }
        Ok(())
    };
    let t = threads().min(n.div_ceil(64)).max(1);
    if t == 1 || n * k * rows < (1 << 18) {
        let mut out = vec![0.0; rows * n];
        work(0, n, &mut out)?;
        y.copy_from_slice(&out);
        return Ok(());
    }
    let chunk = n.div_ceil(t);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..t)
            .map(|i| {
                let (lo, hi) = (i * chunk, ((i + 1) * chunk).min(n));
                sc.spawn(move || {
                    let mut out = vec![0.0; rows * hi.saturating_sub(lo)];
                    work(lo, hi.max(lo), &mut out).map(|()| (lo, hi.max(lo), out))
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("matmul worker"))
            .collect::<Result<_, _>>()
    })?;
    for (lo, hi, out) in parts {
        let m = hi - lo;
        for r in 0..rows {
            y[r * n + lo..r * n + hi].copy_from_slice(&out[r * m..(r + 1) * m]);
        }
    }
    Ok(())
}

/// `Σ a[i] b[i]` in f32 with 8 partial sums (vectorizes; the order is fixed).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn vec_of(m: &Matrix) -> Result<Vec<f32>, DraftError> {
    m.to_f32().map_err(werr)
}

impl<'a> DFlash<'a, Host> {
    /// The f32 reference.
    pub fn new(v: &DFlashViews<'a>) -> Result<Self, DraftError> {
        Self::with_device(v, Host)
    }
}

impl<'a, D: DraftDevice<'a>> DFlash<'a, D> {
    /// The drafter with its matrices prepared by `dev`.
    pub fn with_device(v: &DFlashViews<'a>, dev: D) -> Result<Self, DraftError> {
        let mat = |t: &QTensor<'a>| dev.prepare(t);
        let host = |t: &QTensor<'a>| Matrix::from_view(t).map_err(werr);
        // a 1-D (or base-kernel 3-D) tensor as f32, whatever its stored rows
        let flat = |t: &QTensor<'a>| -> Result<Vec<f32>, DraftError> {
            let m = Matrix::new(t.ty, t.cols, t.rows * t.n, t.data()).map_err(werr)?;
            vec_of(&m)
        };
        let cfg = v.config.clone();
        let d = cfg.head_dim;
        let inv_freq = (0..d / 2)
            .map(|i| (cfg.rope_theta as f64).powf(-((2 * i) as f64) / d as f64))
            .collect();
        let layers = v
            .layers
            .iter()
            .map(|l| {
                Ok(Layer {
                    attn_norm: flat(&l.attn_norm)?,
                    ffn_norm: flat(&l.ffn_norm)?,
                    q_norm: flat(&l.q_norm)?,
                    k_norm: flat(&l.k_norm)?,
                    q: mat(&l.q)?,
                    k: mat(&l.k)?,
                    v: mat(&l.v)?,
                    o: mat(&l.o)?,
                    gate: mat(&l.gate)?,
                    up: mat(&l.up)?,
                    down: mat(&l.down)?,
                    attn_proj: mat(&l.attn_conv_proj)?,
                    attn_base: flat(&l.attn_conv_base)?,
                    ffn_proj: mat(&l.ffn_conv_proj)?,
                    ffn_base: flat(&l.ffn_conv_base)?,
                })
            })
            .collect::<Result<_, DraftError>>()?;
        Ok(Self {
            fc: mat(&v.fc)?,
            hidden_norm: flat(&v.hidden_norm)?,
            output_norm: flat(&v.output_norm)?,
            sel_proj: mat(&v.sel_proj)?,
            pred_cb: host(&v.pred_codebook)?,
            succ_cb: host(&v.succ_codebook)?,
            layers,
            inv_freq,
            cfg,
            dev,
            pool: ThreadPool::new(threads().clamp(1, 8), None),
        })
    }

    fn kv(&self) -> usize {
        self.cfg.kv_heads * self.cfg.head_dim
    }

    pub fn context(&self) -> Context {
        Context {
            start: 0,
            next: 0,
            k: vec![Vec::new(); self.layers.len()],
            v: vec![Vec::new(); self.layers.len()],
        }
    }

    /// Per-head RMSNorm with `w`, then the NeoX rotary at `pos`, on `heads × head_dim` values.
    fn norm_rope(&self, x: &mut [f32], w: &[f32], pos: usize) {
        let d = self.cfg.head_dim;
        let half = d / 2;
        let mut y = vec![0.0; d];
        for h in x.chunks_mut(d) {
            rms_norm(h, Some(w), self.cfg.eps, &mut y);
            for i in 0..half {
                let a = pos as f64 * self.inv_freq[i];
                let (s, c) = (a.sin() as f32, a.cos() as f32);
                let (x0, x1) = (y[i], y[i + half]);
                h[i] = x0 * c - x1 * s;
                h[i + half] = x1 * c + x0 * s;
            }
        }
    }

    /// See [`BlockDrafter::observe`].
    pub fn observe_rows(
        &self,
        ctx: &mut Context,
        pos0: usize,
        features: &[f32],
    ) -> Result<(), DraftError> {
        let (h, f, kv) = (self.cfg.hidden, self.cfg.feature_width(), self.kv());
        if !features.len().is_multiple_of(f) {
            return Err(DraftError(format!(
                "{} feature values, not rows of {f}",
                features.len()
            )));
        }
        let n = features.len() / f;
        if n == 0 {
            return Ok(());
        }
        if pos0 > ctx.next || pos0 < ctx.start {
            ctx.clear_at(pos0);
        } else {
            ctx.truncate(pos0, kv);
        }
        let mut t = vec![0.0; n * h];
        self.dev.matmul(&self.fc, features, n, &mut t)?;
        let mut tn = vec![0.0; n * h];
        for (x, y) in t.chunks(h).zip(tn.chunks_mut(h)) {
            rms_norm(x, Some(&self.hidden_norm), self.cfg.eps, y);
        }
        let (mut k, mut v) = (vec![0.0; n * kv], vec![0.0; n * kv]);
        for (l, lw) in self.layers.iter().enumerate() {
            self.dev
                .matmul_many(&[&lw.k, &lw.v], &tn, n, &mut [&mut k, &mut v])?;
            for (r, kr) in k.chunks_mut(kv).enumerate() {
                self.norm_rope(kr, &lw.k_norm, pos0 + r);
            }
            ctx.k[l].extend_from_slice(&k);
            ctx.v[l].extend_from_slice(&v);
        }
        ctx.next = pos0 + n;
        // keep about one window: older rows are never read again
        let w = self.cfg.window;
        if ctx.next - ctx.start > 2 * w {
            let drop = ctx.next - ctx.start - w;
            for l in 0..self.layers.len() {
                ctx.k[l].drain(..drop * kv);
                ctx.v[l].drain(..drop * kv);
            }
            ctx.start += drop;
        }
        Ok(())
    }

    /// The two-tap convolution `side` (0: prepare, 1: finish) of `x` (`rows × hidden`).
    fn conv(&self, x: &[f32], dynk: &[f32], base: &[f32], side: usize, out: &mut [f32]) {
        let (h, grp) = (self.cfg.hidden, self.cfg.conv_group);
        let g = h / grp;
        let pn = self.cfg.conv_proj_rows();
        let (b0, b1) = (
            &base[2 * side * h..(2 * side + 1) * h],
            &base[(2 * side + 1) * h..(2 * side + 2) * h],
        );
        for (t, o) in out.chunks_mut(h).enumerate() {
            let d = &dynk[t * pn..(t + 1) * pn];
            let (d0, d1) = (
                &d[2 * side * g..(2 * side + 1) * g],
                &d[(2 * side + 1) * g..(2 * side + 2) * g],
            );
            for c in 0..h {
                let x0 = x[t * h + c];
                let x1 = if t > 0 { x[(t - 1) * h + c] } else { 0.0 };
                o[c] = (b0[c] + d0[c / grp]) * x0 + (b1[c] + d1[c / grp]) * x1;
            }
        }
    }

    /// One block pass: `ids` at positions `start ..`; returns the drafts (`ids.len() − 1`) and
    /// what led to them.
    pub fn pass(
        &self,
        ctx: &mut Context,
        target: &mut dyn DraftTarget,
        ids: &[u32],
        start: usize,
    ) -> Result<PassOut, DraftError> {
        let c = &self.cfg;
        let (h, d, kv, b) = (c.hidden, c.head_dim, self.kv(), ids.len());
        if b < 2 || b > c.block {
            return Err(DraftError(format!("block of {b} rows (2..={})", c.block)));
        }
        ctx.truncate(start, kv);
        let (hq, hkv) = (c.q_heads, c.kv_heads);
        let grp = hq / hkv;
        let qd = hq * d;
        let pn = c.conv_proj_rows();
        let scale = 1.0 / (d as f32).sqrt();
        let mut res = vec![0.0; b * h];
        target.embed(ids, &mut res)?;
        let (mut xn, mut xc, mut mix) = (vec![0.0; b * h], vec![0.0; b * h], vec![0.0; b * h]);
        let mut dynk = vec![0.0; b * pn];
        let (mut q, mut k, mut v) = (vec![0.0; b * qd], vec![0.0; b * kv], vec![0.0; b * kv]);
        let mut att = vec![0.0; b * qd];
        let (mut gate, mut up) = (vec![0.0; b * c.inter], vec![0.0; b * c.inter]);
        let mut mlp: Option<Vec<f32>> = None;
        // context rows each block row may read: positions [lo, start) held by the context
        let ctx_rows = |j: usize| -> (usize, usize) {
            let lo = (start + j + 1).saturating_sub(c.window).max(ctx.start);
            let hi = start.min(ctx.next);
            (lo.min(hi), hi)
        };
        for (l, lw) in self.layers.iter().enumerate() {
            if let Some(m) = &mlp {
                res.iter_mut().zip(m).for_each(|(r, m)| *r += m);
            }
            // attention sublayer
            for (x, y) in res.chunks(h).zip(xn.chunks_mut(h)) {
                rms_norm(x, Some(&lw.attn_norm), c.eps, y);
            }
            self.dev.matmul(&lw.attn_proj, &xn, b, &mut dynk)?;
            self.conv(&xn, &dynk, &lw.attn_base, 0, &mut xc);
            self.dev.matmul_many(
                &[&lw.q, &lw.k, &lw.v],
                &xc,
                b,
                &mut [&mut q, &mut k, &mut v],
            )?;
            for j in 0..b {
                self.norm_rope(&mut q[j * qd..(j + 1) * qd], &lw.q_norm, start + j);
                self.norm_rope(&mut k[j * kv..(j + 1) * kv], &lw.k_norm, start + j);
            }
            let (ck, cv) = (&ctx.k[l], &ctx.v[l]);
            let spans: Vec<(usize, usize)> = (0..b).map(ctx_rows).collect();
            let cstart = ctx.start;
            // one (row, head) per task, rows of `att` written by their task only
            let parts = Mutex::new(Vec::new());
            let (q, k, v) = (&q, &k, &v);
            self.pool.run(&|i, n| {
                let tasks = part(b * hq, i, n);
                let mut out = vec![0.0f32; tasks.len() * d];
                let mut s = Vec::new();
                for (t, o) in tasks.clone().zip(out.chunks_mut(d)) {
                    let (j, hh) = (t / hq, t % hq);
                    let (lo, hi) = spans[j];
                    let bh = if c.causal { j + 1 } else { b };
                    let kh = hh / grp;
                    let qr = &q[j * qd + hh * d..j * qd + (hh + 1) * d];
                    let key = |i: usize| -> (&[f32], &[f32]) {
                        let o = kh * d;
                        if i < hi - lo {
                            let r = lo + i - cstart;
                            (
                                &ck[r * kv + o..r * kv + o + d],
                                &cv[r * kv + o..r * kv + o + d],
                            )
                        } else {
                            let r = i - (hi - lo);
                            (
                                &k[r * kv + o..r * kv + o + d],
                                &v[r * kv + o..r * kv + o + d],
                            )
                        }
                    };
                    let nk = hi - lo + bh;
                    s.clear();
                    s.extend((0..nk).map(|i| dot(qr, key(i).0) * scale));
                    let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for x in s.iter_mut() {
                        *x = (*x - m).exp();
                        sum += *x;
                    }
                    for (i, &p) in s.iter().enumerate() {
                        let vr = key(i).1;
                        let p = p / sum;
                        o.iter_mut().zip(vr).for_each(|(o, &x)| *o += p * x);
                    }
                }
                parts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((tasks.start, out));
            });
            for (t0, out) in parts.into_inner().unwrap_or_else(|e| e.into_inner()) {
                att[t0 * d..t0 * d + out.len()].copy_from_slice(&out);
            }
            self.dev.matmul(&lw.o, &att, b, &mut mix)?;
            self.conv(&mix, &dynk, &lw.attn_base, 1, &mut xc);
            res.iter_mut().zip(&xc).for_each(|(r, x)| *r += x);
            // MLP sublayer
            for (x, y) in res.chunks(h).zip(xn.chunks_mut(h)) {
                rms_norm(x, Some(&lw.ffn_norm), c.eps, y);
            }
            self.dev.matmul(&lw.ffn_proj, &xn, b, &mut dynk)?;
            self.conv(&xn, &dynk, &lw.ffn_base, 0, &mut xc);
            self.dev
                .matmul_many(&[&lw.gate, &lw.up], &xc, b, &mut [&mut gate, &mut up])?;
            gate.iter_mut()
                .zip(&up)
                .for_each(|(g, u)| *g = silu(*g) * u);
            self.dev.matmul(&lw.down, &gate, b, &mut mix)?;
            let mut m = vec![0.0; b * h];
            self.conv(&mix, &dynk, &lw.ffn_base, 1, &mut m);
            mlp = Some(m);
        }
        if let Some(m) = &mlp {
            res.iter_mut().zip(m).for_each(|(r, m)| *r += m);
        }
        let mut hidden = vec![0.0; b * h];
        for (x, y) in res.chunks(h).zip(hidden.chunks_mut(h)) {
            rms_norm(x, Some(&self.output_norm), c.eps, y);
        }
        // the target's head on the draft rows, the selector's projection
        let rows = b - 1;
        let mut logits = vec![0.0; rows * c.vocab];
        target.head(&hidden[h..], &mut logits)?;
        let mut hp = vec![0.0; rows * c.sel_rank];
        self.dev
            .matmul(&self.sel_proj, &hidden[h..], rows, &mut hp)?;
        let r = c.sel_rank;
        let (mut pr, mut sr) = (vec![0.0; r], vec![0.0; r]);
        let mut pred = ids[0];
        let mut drafts = Vec::with_capacity(rows);
        let mut candidates = Vec::with_capacity(rows);
        let tops = Mutex::new(vec![Vec::new(); rows]);
        self.pool.run(&|i, n| {
            for j in part(rows, i, n) {
                let t = top_k(&logits[j * c.vocab..(j + 1) * c.vocab], c.sel_topk);
                tops.lock().unwrap_or_else(|e| e.into_inner())[j] = t;
            }
        });
        let tops = tops.into_inner().unwrap_or_else(|e| e.into_inner());
        for (j, top) in tops.iter().enumerate() {
            self.pred_cb.row(pred as usize, &mut pr).map_err(werr)?;
            let hj = &hp[j * r..(j + 1) * r];
            let ph: Vec<f32> = pr.iter().zip(hj).map(|(a, b)| a * b).collect();
            let mut cand: Vec<(u32, f32, f32)> = Vec::with_capacity(top.len());
            let mut best = 0;
            for (i, &(t, lg)) in top.iter().enumerate() {
                self.succ_cb.row(t as usize, &mut sr).map_err(werr)?;
                let sc = lg + dot(&ph, &sr);
                if i > 0 && sc > cand[best].2 {
                    best = i;
                }
                cand.push((t, lg, sc));
            }
            pred = cand[best].0;
            drafts.push(pred);
            candidates.push(cand);
        }
        Ok(PassOut {
            drafts,
            hidden,
            candidates,
        })
    }
}

/// The `k` best of `row` as `(index, value)`, best first; ties go to the lower index.
pub fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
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

fn ctx_of(ctx: &mut DraftContext) -> Result<&mut Context, DraftError> {
    ctx.downcast_mut::<Context>()
        .ok_or_else(|| DraftError("not a DFlash context".into()))
}

impl<'a, D: DraftDevice<'a>> BlockDrafter for DFlash<'a, D> {
    fn target_layers(&self) -> &[usize] {
        &self.cfg.target_layers
    }

    fn block(&self) -> usize {
        self.cfg.block
    }

    fn new_context(&self) -> DraftContext {
        Box::new(self.context()) as Box<dyn Any + Send>
    }

    fn observe(
        &self,
        ctx: &mut DraftContext,
        pos0: usize,
        features: &[f32],
    ) -> Result<(), DraftError> {
        self.observe_rows(ctx_of(ctx)?, pos0, features)
    }

    fn draft(
        &self,
        ctx: &mut DraftContext,
        target: &mut dyn DraftTarget,
        anchor: u32,
        start: usize,
        n: usize,
    ) -> Result<Draft, DraftError> {
        let rows = (n + 1).min(self.cfg.block);
        if rows < 2 {
            return Ok(Draft::default());
        }
        let mut ids = vec![self.cfg.mask_token; rows];
        ids[0] = anchor;
        let out = self.pass(ctx_of(ctx)?, target, &ids, start)?;
        Ok(Draft { tokens: out.drafts })
    }
}

#[cfg(test)]
#[path = "dflash_tests.rs"]
mod tests;

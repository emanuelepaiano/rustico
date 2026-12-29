//! [`FastCpuBackend`]: the model on the CPU alone, at the speed of its memory.
//!
//! The same blocks as the reference ([`crate::CpuBackend`]), whose states and formats it shares:
//! - products on the GGUF blocks as stored, with quantized activations as llama.cpp does
//!   (`fast::matrix`), so the results differ from the f32 reference by that rounding;
//! - every op takes all the tokens of a batch at once and reads each weight row once for all of
//!   them: one token is bound by the memory bandwidth, a prompt by the arithmetic;
//! - one pool of pinned threads, that wait for the next op spinning (there are hundreds a token).

mod attention;
pub(crate) mod matrix;
mod state;

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews,
};
use rustico_backend::{AttentionMark, Backend, EngramMark, QTensor, host};

use crate::CpuBackend;
use crate::engram::EngramRows;
use crate::kernels::experts::{CpuExperts, ExpertLayer, ExpertTensor, Out, Pair};
use crate::kernels::float;
use crate::reference::deltanet::{conv_step, softplus};
use crate::reference::engram;
use crate::reference::qsa::QsaCache;
use crate::reference::{Matrix, WeightError, sigmoid};
use crate::threads::{ThreadPool, physical_cores};
pub use attention::FastAttention;
pub use matrix::FastMatrix;
use matrix::{Activations, each, each_chunk};
pub use state::{FastDeltaNetState, FastEngramState};

/// How long the threads wait for the next op before they sleep: longer than any serial stretch
/// inside a token, much shorter than the wait for a request.
const SPIN: Duration = Duration::from_micros(300);

/// Room of the ops, reused from one call to the next.
#[derive(Default)]
struct Scratch {
    acts: Activations,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    pairs: Vec<Pair>,
}

/// `v` with at least `n` values, as a slice of `n`.
fn sized(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

pub struct FastCpuBackend {
    /// The backend of the reference: states, buffers, snapshots.
    r: CpuBackend,
    experts: CpuExperts,
    scratch: Mutex<Scratch>,
    engram_cache: usize,
}

impl FastCpuBackend {
    /// `threads` = `None`: one per physical core.
    pub fn new(threads: Option<usize>) -> Self {
        let cores = physical_cores();
        let n = threads.unwrap_or(cores.len()).max(1);
        let pin = (n <= cores.len()).then_some(&cores[..]);
        Self {
            r: CpuBackend::new(),
            experts: CpuExperts::new(ThreadPool::with_spin(n, pin, SPIN)),
            scratch: Mutex::default(),
            engram_cache: 256 << 20,
        }
    }

    /// Bytes of Engram rows kept in RAM.
    pub fn with_engram_cache(mut self, bytes: usize) -> Self {
        self.engram_cache = bytes;
        self
    }

    pub fn threads(&self) -> usize {
        self.experts.threads()
    }

    fn pool(&self) -> &ThreadPool {
        self.experts.pool()
    }

    fn scratch(&self) -> MutexGuard<'_, Scratch> {
        self.scratch.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn shape(what: &str, msg: String) -> WeightError {
    WeightError::Shape {
        name: what.into(),
        msg,
    }
}

/// Checks that `buf` holds `n` rows of `width`.
fn fits(what: &str, buf: &[f32], n: usize, width: usize) -> Result<(), WeightError> {
    if buf.len() < n * width {
        return Err(shape(
            what,
            format!("buffer of {} f32 for {n} × {width}", buf.len()),
        ));
    }
    Ok(())
}

fn vector(t: &QTensor<'_>) -> Result<Vec<f32>, WeightError> {
    Matrix::from_view(t)?.to_f32()
}

pub struct FastHcMix<'m> {
    norm: Vec<f32>,
    down: FastMatrix<'m>,
    up: FastMatrix<'m>,
}

pub struct FastDeltaNet<'m> {
    qkvz: FastMatrix<'m>,
    beta_alpha: FastMatrix<'m>,
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: FastMatrix<'m>,
}

struct Shared<'m> {
    up: FastMatrix<'m>,
    gate: FastMatrix<'m>,
    down: FastMatrix<'m>,
    gate_inp: Vec<f32>,
}

/// The routed experts.
enum Routed<'m> {
    /// Types with Q8_K kernels, all the experts of a batch in one job.
    Layer(ExpertLayer<'m>),
    /// The others, with the generic products.
    Each(Vec<[FastMatrix<'m>; 3]>),
}

pub struct FastMoe<'m> {
    router: FastMatrix<'m>,
    routed: Routed<'m>,
    shared: Option<Shared<'m>>,
}

pub struct FastEngram<'m> {
    /// Everything but the table, which is read through `rows`.
    w: engram::EngramWeights<'m>,
    key: FastMatrix<'m>,
    value: FastMatrix<'m>,
    rows: Mutex<EngramRows<'m>>,
}

/// One expert on the tokens of its pairs, on this thread; `set(slot, output)`.
fn expert(
    experts: &[[FastMatrix<'_>; 3]],
    run: &[Pair],
    x: &[f32],
    ne: usize,
    set: &dyn Fn(usize, &[f32]),
) -> Result<(), WeightError> {
    let [up, gate, down] = &experts[run[0].expert as usize];
    let (k, ff) = (run.len(), up.rows());
    let mut xe = Vec::with_capacity(k * ne);
    for p in run {
        xe.extend_from_slice(&x[p.token as usize * ne..][..ne]);
    }
    let mut acts = Activations::default();
    let (mut u, mut g, mut y) = (vec![0f32; k * ff], vec![0f32; k * ff], vec![0f32; k * ne]);
    up.mul(None, &mut acts, &xe, &mut u, k)?;
    gate.mul(None, &mut acts, &xe, &mut g, k)?;
    float::swiglu(&mut g, &u);
    down.mul(None, &mut acts, &g, &mut y, k)?;
    for (p, v) in run.iter().zip(y.chunks(ne)) {
        set(p.slot as usize, v);
    }
    Ok(())
}

impl<'m> FastEngram<'m> {
    fn rows(&self) -> MutexGuard<'_, EngramRows<'m>> {
        self.rows.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Backend for FastCpuBackend {
    type Error = WeightError;
    type Buffer = Vec<f32>;

    type Vector<'m> = Vec<f32>;
    type Matrix<'m> = FastMatrix<'m>;
    type Embedding<'m> = Matrix<'m>;
    type HcMix<'m> = FastHcMix<'m>;
    type DeltaNet<'m> = FastDeltaNet<'m>;
    type Attention<'m> = FastAttention<'m>;
    type Moe<'m> = FastMoe<'m>;
    type Engram<'m> = FastEngram<'m>;
    type FusedMoe<'m> = ();

    type DeltaNetState = FastDeltaNetState;
    type AttentionState = QsaCache;
    type EngramState = FastEngramState;

    fn name(&self) -> &str {
        "cpu"
    }

    fn alloc(&self, len: usize) -> Result<Vec<f32>, WeightError> {
        self.r.alloc(len)
    }

    fn upload(&self, src: &[f32], dst: &mut Vec<f32>) -> Result<(), WeightError> {
        self.r.upload(src, dst)
    }

    fn download(&self, src: &Vec<f32>, dst: &mut [f32]) -> Result<(), WeightError> {
        self.r.download(src, dst)
    }

    fn copy_rows(
        &self,
        src: &Vec<f32>,
        src_row: usize,
        dst: &mut Vec<f32>,
        dst_row: usize,
        rows: usize,
        width: usize,
    ) -> Result<(), WeightError> {
        self.r.copy_rows(src, src_row, dst, dst_row, rows, width)
    }

    fn prepare_vector<'m>(&self, t: &QTensor<'m>) -> Result<Vec<f32>, WeightError> {
        vector(t)
    }

    fn prepare_matrix<'m>(&self, t: &QTensor<'m>) -> Result<FastMatrix<'m>, WeightError> {
        FastMatrix::new(t)
    }

    fn prepare_embedding<'m>(&self, t: &QTensor<'m>) -> Result<Matrix<'m>, WeightError> {
        Matrix::from_view(t)
    }

    fn prepare_hc_mix<'m>(
        &self,
        _: &HcDims,
        v: &HcMixViews<'m>,
    ) -> Result<FastHcMix<'m>, WeightError> {
        Ok(FastHcMix {
            norm: vector(&v.norm)?,
            down: FastMatrix::new(&v.down)?,
            up: FastMatrix::new(&v.up)?,
        })
    }

    fn prepare_delta_net<'m>(
        &self,
        _: &DeltaNetDims,
        v: &DeltaNetViews<'m>,
    ) -> Result<FastDeltaNet<'m>, WeightError> {
        Ok(FastDeltaNet {
            qkvz: FastMatrix::new(&v.qkvz)?,
            beta_alpha: FastMatrix::new(&v.beta_alpha)?,
            conv1d: vector(&v.conv1d)?,
            dt_bias: vector(&v.dt_bias)?,
            a: vector(&v.a)?,
            norm: vector(&v.norm)?,
            out: FastMatrix::new(&v.out)?,
        })
    }

    fn prepare_attention<'m>(
        &self,
        _: &QsaDims,
        v: &QsaViews<'m>,
    ) -> Result<FastAttention<'m>, WeightError> {
        FastAttention::new(v)
    }

    fn prepare_moe<'m>(&self, _: &MoeDims, v: &MoeViews<'m>) -> Result<FastMoe<'m>, WeightError> {
        let tensor = |t: &QTensor<'m>| ExpertTensor {
            ty: t.ty,
            rows: t.rows,
            cols: t.cols,
            data: t.data(),
        };
        let layer = ExpertLayer {
            gate: tensor(&v.gate),
            up: tensor(&v.up),
            down: tensor(&v.down),
        };
        let routed = if layer.check().is_ok() {
            Routed::Layer(layer)
        } else {
            Routed::Each(
                (0..v.up.n)
                    .map(|e| {
                        Ok([
                            FastMatrix::new(&v.up.matrix(e))?,
                            FastMatrix::new(&v.gate.matrix(e))?,
                            FastMatrix::new(&v.down.matrix(e))?,
                        ])
                    })
                    .collect::<Result<_, WeightError>>()?,
            )
        };
        let shared = match &v.shared {
            Some(s) => Some(Shared {
                up: FastMatrix::new(&s.up)?,
                gate: FastMatrix::new(&s.gate)?,
                down: FastMatrix::new(&s.down)?,
                gate_inp: vector(&s.gate_inp)?,
            }),
            None => None,
        };
        Ok(FastMoe {
            router: FastMatrix::new(&v.router)?,
            routed,
            shared,
        })
    }

    fn prepare_engram<'m>(
        &self,
        _: &EngramParams,
        v: &EngramViews<'m>,
    ) -> Result<FastEngram<'m>, WeightError> {
        Ok(FastEngram {
            w: engram::EngramWeights::from_views(v)?,
            key: FastMatrix::new(&v.key)?,
            value: FastMatrix::new(&v.value)?,
            rows: Mutex::new(EngramRows::new(
                v.table.ty,
                v.table.cols,
                v.table.data(),
                self.engram_cache,
            )),
        })
    }

    fn new_delta_net_state(&self, d: &DeltaNetDims) -> Result<FastDeltaNetState, WeightError> {
        Ok(FastDeltaNetState::new(d))
    }

    fn new_attention_state(&self, d: &QsaDims) -> Result<QsaCache, WeightError> {
        self.r.new_attention_state(d)
    }

    fn new_engram_state(&self, p: &EngramParams) -> Result<FastEngramState, WeightError> {
        self.r.new_engram_state(p).map(FastEngramState::new)
    }

    fn set_rope_positions(
        &self,
        st: &mut QsaCache,
        pos: Option<Vec<i32>>,
    ) -> Result<(), WeightError> {
        self.r.set_rope_positions(st, pos)
    }

    fn embed(&self, w: &Matrix<'_>, tokens: &[u32], out: &mut Vec<f32>) -> Result<(), WeightError> {
        self.r.embed(w, tokens, out)
    }

    fn matmul(
        &self,
        w: &FastMatrix<'_>,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("matmul x", x, n, w.cols())?;
        fits("matmul y", y, n, w.rows())?;
        w.mul(self.pool(), &mut self.scratch().acts, x, y, n)
    }

    fn rms_norm(
        &self,
        w: &Vec<f32>,
        eps: f32,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        rows: usize,
    ) -> Result<(), WeightError> {
        let k = w.len();
        fits("rms_norm x", x, rows, k)?;
        fits("rms_norm y", y, rows, k)?;
        each_chunk(self.pool(), &mut y[..rows * k], k, &|t, y| {
            float::rms_norm(&x[t * k..(t + 1) * k], Some(w), eps, y)
        });
        Ok(())
    }

    fn hc_init(
        &self,
        d: &HcDims,
        x: &Vec<f32>,
        res: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        self.r.hc_init(d, x, res, n)
    }

    fn hc_concat(
        &self,
        d: &HcDims,
        e: &Vec<f32>,
        h: &Vec<f32>,
        out: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        self.r.hc_concat(d, e, h, out, n)
    }

    fn hc_mix(
        &self,
        d: &HcDims,
        w: &FastHcMix<'_>,
        res: &Vec<f32>,
        y: &mut Vec<f32>,
        inject: Option<&mut Vec<f32>>,
        n: usize,
    ) -> Result<(), WeightError> {
        let (ne, width, down) = (d.n_embd, d.width(), w.down.rows());
        fits("hc_mix res", res, n, width)?;
        fits("hc_mix y", y, n, ne)?;
        let pool = self.pool();
        let s = &mut *self.scratch();
        let xn = sized(&mut s.a, n * width);
        each_chunk(pool, xn, ne, &|i, xn| {
            let (t, st) = (i / d.count, i % d.count);
            float::rms_norm(
                &res[t * width + st * ne..][..ne],
                Some(&w.norm[st * ne..(st + 1) * ne]),
                d.eps,
                xn,
            )
        });
        let lo = sized(&mut s.b, n * down);
        w.down.mul(pool, &mut s.acts, xn, lo, n)?;
        let inv = 1.0 / d.count as f32;
        for v in lo.iter_mut() {
            *v *= inv;
        }
        if let Some(inj) = inject {
            fits("hc_mix inject", inj, n, d.count)?;
            if down != d.low_rank + d.count {
                return Err(shape("hc_mix", "mixer has no inject rows".into()));
            }
            for (i, lo) in inj.chunks_mut(d.count).zip(lo.chunks(down)) {
                i.copy_from_slice(&lo[d.low_rank..]);
            }
        }
        let low = sized(&mut s.c, n * d.low_rank);
        for (low, lo) in low.chunks_mut(d.low_rank).zip(lo.chunks(down)) {
            low.copy_from_slice(&lo[..d.low_rank]);
        }
        float::silu(low);
        let gate = sized(&mut s.d, n * width);
        w.up.mul(pool, &mut s.acts, low, gate, n)?;
        each_chunk(pool, &mut y[..n * ne], ne, &|t, y| {
            y.fill(0.0);
            for st in 0..d.count {
                let r = t * width + st * ne..t * width + (st + 1) * ne;
                float::add_gated(y, &xn[r.clone()], &gate[r]);
            }
            for o in y {
                *o *= inv;
            }
        });
        Ok(())
    }

    fn hc_combine(
        &self,
        d: &HcDims,
        res: &mut Vec<f32>,
        out: &Vec<f32>,
        inject: &Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let (ne, width) = (d.n_embd, d.width());
        fits("hc_combine res", res, n, width)?;
        fits("hc_combine out", out, n, ne)?;
        fits("hc_combine inject", inject, n, d.count)?;
        each_chunk(self.pool(), &mut res[..n * width], width, &|t, r| {
            for (r, &i) in r.chunks_mut(ne).zip(&inject[t * d.count..]) {
                float::axpy(2.0 * sigmoid(i), &out[t * ne..(t + 1) * ne], r);
            }
        });
        Ok(())
    }

    fn delta_net(
        &self,
        d: &DeltaNetDims,
        w: &FastDeltaNet<'_>,
        x: &Vec<f32>,
        state: &mut FastDeltaNetState,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("delta_net x", x, n, w.qkvz.cols())?;
        fits("delta_net y", y, n, w.out.rows())?;
        let pool = self.pool();
        let s = &mut *self.scratch();
        let (hd, ch, vd, nv) = (d.head_dim, d.conv_channels(), d.v_dim(), d.n_v_heads);
        let (width, k1) = (w.qkvz.rows(), d.conv_kernel - 1);
        let qkvz = sized(&mut s.a, n * width);
        w.qkvz.mul(pool, &mut s.acts, x, qkvz, n)?;
        let ba = sized(&mut s.b, n * w.beta_alpha.rows());
        w.beta_alpha.mul(pool, &mut s.acts, x, ba, n)?;

        let keep = state.begin(d, n);
        let FastDeltaNetState { s: state, log } = state;
        if keep {
            log.conv.copy_from_slice(&state.conv);
            for (x, qkvz) in log.x.chunks_mut(ch).zip(qkvz.chunks(width)) {
                x.copy_from_slice(&qkvz[..ch]);
            }
        }

        // Heads of q, k and v on their own: the convolution of every token in order, SiLU, and
        // the L2 norm of the heads of q and k.
        let conv = sized(&mut s.c, n * ch);
        let (qkvz, c) = (&*qkvz, Out(conv.as_mut_ptr()));
        each_chunk(pool, &mut state.conv, hd * k1, &|h, st| {
            let taps = &w.conv1d[h * hd * d.conv_kernel..(h + 1) * hd * d.conv_kernel];
            let mut tmp = vec![0f32; hd];
            for t in 0..n {
                // SAFETY: head `h` of token `t` is written here only; `conv` has `n × ch` values
                // and is not used until `each_chunk` returns.
                let o = unsafe { std::slice::from_raw_parts_mut(c.at(t * ch + h * hd), hd) };
                let x = &qkvz[t * width + h * hd..][..hd];
                if h < 2 * d.n_k_heads {
                    conv_step(x, taps, d.conv_kernel, st, &mut tmp);
                    float::silu(&mut tmp);
                    float::rms_norm(&tmp, None, d.eps / hd as f32, o);
                    let s = 1.0 / (hd as f32).sqrt();
                    o.iter_mut().for_each(|v| *v *= s);
                } else {
                    conv_step(x, taps, d.conv_kernel, st, o);
                    float::silu(o);
                }
            }
        });

        // Each V head goes through all the tokens with its memory in the cache.
        let (conv, ba) = (&*conv, &*ba);
        let gated = sized(&mut s.d, n * vd);
        let g = Out(gated.as_mut_ptr());
        let (nba, qk) = (w.beta_alpha.rows(), d.qk_dim());
        if keep {
            for (k, c) in log.k.chunks_mut(qk).zip(conv.chunks(ch)) {
                k.copy_from_slice(&c[qk..2 * qk]);
            }
        }
        let (base, updates) = (Out(log.ssm.as_mut_ptr()), Out(log.updates.as_mut_ptr()));
        let scale = 1.0 / (hd as f32).sqrt();
        each_chunk(pool, &mut state.ssm, hd * hd, &|h, m| {
            let kh = h % d.n_k_heads * hd;
            let mut o = vec![0f32; hd];
            let mut unused = vec![0f32; hd + 1];
            if keep {
                // SAFETY: `begin` gave `ssm` the size of the memories, and this is head `h`'s.
                unsafe { std::slice::from_raw_parts_mut(base.at(h * hd * hd), hd * hd) }
                    .copy_from_slice(m);
            }
            for t in 0..n {
                let update = if keep {
                    // SAFETY: `begin` made room for `heads × n` updates of `hd + 1` values, and
                    // this one is written here only.
                    unsafe {
                        std::slice::from_raw_parts_mut(updates.at((h * n + t) * (hd + 1)), hd + 1)
                    }
                } else {
                    &mut unused[..]
                };
                let (c, ba) = (&conv[t * ch..(t + 1) * ch], &ba[t * nba..(t + 1) * nba]);
                let log_decay = softplus(ba[nv + h] + w.dt_bias[h]) * w.a[h];
                let decay = log_decay.exp();
                update[0] = decay;
                float::delta_head(
                    m,
                    &c[kh..kh + hd],
                    &c[qk + kh..qk + kh + hd],
                    &c[2 * qk + h * hd..][..hd],
                    decay,
                    sigmoid(ba[h]),
                    scale,
                    &mut o,
                    &mut update[1..],
                );
                // SAFETY: head `h` of token `t` is written here only; `gated` has `n × vd` values.
                let y = unsafe { std::slice::from_raw_parts_mut(g.at(t * vd + h * hd), hd) };
                float::rms_norm(&o, Some(&w.norm), d.eps, y);
                float::gate(y, &qkvz[t * width + ch + h * hd..][..hd]);
            }
        });
        w.out.mul(pool, &mut s.acts, gated, y, n)
    }

    fn sparse_attention(
        &self,
        d: &QsaDims,
        w: &FastAttention<'_>,
        x: &Vec<f32>,
        state: &mut QsaCache,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        fits("sparse_attention x", x, n, w.cols())?;
        fits("sparse_attention y", y, n, w.rows())?;
        let s = &mut *self.scratch();
        w.forward(self.pool(), &mut s.acts, d, x, state, y, n)
    }

    fn moe_ffn(
        &self,
        d: &MoeDims,
        w: &FastMoe<'_>,
        x: &Vec<f32>,
        y: &mut Vec<f32>,
        n: usize,
    ) -> Result<(), WeightError> {
        let ne = w.router.cols();
        fits("moe_ffn x", x, n, ne)?;
        fits("moe_ffn y", y, n, ne)?;
        let pool = self.pool();
        let s = &mut *self.scratch();
        let (x, used) = (&x[..n * ne], d.n_used);
        let logits = sized(&mut s.a, n * d.n_expert);
        w.router.mul(pool, &mut s.acts, x, logits, n)?;
        // For every token, its experts (as pairs) and their weights, best first.
        let weights = sized(&mut s.b, n * used);
        s.pairs.clear();
        for (t, l) in logits.chunks(d.n_expert).enumerate() {
            let (experts, wt) = host::route(d, &host::softmax(l));
            weights[t * used..(t + 1) * used].copy_from_slice(&wt);
            s.pairs
                .extend(experts.iter().enumerate().map(|(i, &e)| Pair {
                    expert: e as u32,
                    token: t as u32,
                    slot: (t * used + i) as u32,
                }));
        }
        let out = sized(&mut s.c, n * used * ne);
        match &w.routed {
            Routed::Layer(l) => self.experts.run(l, x, &s.pairs, out),
            Routed::Each(experts) => {
                // each expert, with its tokens, on one thread
                s.pairs.sort_unstable();
                let runs: Vec<&[Pair]> = s.pairs.chunk_by(|a, b| a.expert == b.expert).collect();
                let failed = Mutex::new(None);
                let slots = Out(out.as_mut_ptr());
                each(pool, runs.len(), &|i| {
                    let set = |slot: usize, v: &[f32]| {
                        // SAFETY: every pair has its own slot of `ne` values, below `n × used`.
                        unsafe { std::slice::from_raw_parts_mut(slots.at(slot * ne), ne) }
                            .copy_from_slice(v)
                    };
                    if let Err(e) = expert(experts, runs[i], x, ne, &set) {
                        *failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                    }
                });
                if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(e);
                }
            }
        }
        let (out, weights) = (&*out, &*weights);
        each_chunk(pool, &mut y[..n * ne], ne, &|t, y| {
            y.fill(0.0);
            for i in t * used..(t + 1) * used {
                float::axpy(weights[i], &out[i * ne..(i + 1) * ne], y);
            }
        });
        let Some(sh) = &w.shared else { return Ok(()) };
        let ff = sh.up.rows();
        let (u, g) = (sized(&mut s.a, n * ff), sized(&mut s.b, n * ff));
        sh.up.mul(pool, &mut s.acts, x, u, n)?;
        sh.gate.mul(pool, &mut s.acts, x, g, n)?;
        float::swiglu(g, u);
        let o = sized(&mut s.c, n * ne);
        sh.down.mul(pool, &mut s.acts, g, o, n)?;
        let o = &*o;
        each_chunk(pool, &mut y[..n * ne], ne, &|t, y| {
            let r = t * ne..(t + 1) * ne;
            let g = sigmoid(float::dot(&sh.gate_inp, &x[r.clone()]));
            float::axpy(g, &o[r], y);
        });
        Ok(())
    }

    fn engram_prefetch(
        &self,
        p: &EngramParams,
        w: &FastEngram<'_>,
        tokens: &[u32],
        state: &FastEngramState,
    ) -> Result<(), WeightError> {
        w.rows()
            .prefetch(&host::hash_rows_ahead(p, tokens, &state.prev));
        Ok(())
    }

    fn engram_hot_rows(&self, w: &FastEngram<'_>, n: usize) -> Vec<(u32, u32)> {
        w.rows().hot_rows(n)
    }

    fn engram_warm(&self, w: &FastEngram<'_>, prior: &[(u32, u32)]) -> usize {
        w.rows().warm(prior)
    }

    fn engram(
        &self,
        p: &EngramParams,
        w: &FastEngram<'_>,
        tokens: &[u32],
        state: &mut FastEngramState,
        res: &mut Vec<f32>,
    ) -> Result<(), WeightError> {
        let (n, ne, width) = (tokens.len(), p.n_embd, p.width());
        fits("engram res", res, n, width)?;
        let pool = self.pool();
        let s = &mut *self.scratch();
        let emb = sized(&mut s.a, n * w.key.cols());
        {
            let rows = host::hash_rows_ahead(p, tokens, &state.prev);
            let mut table = w.rows();
            for (&r, e) in rows.iter().zip(emb.chunks_mut(p.head_dim)) {
                table.read(r, e).map_err(|e| shape("engram", e))?;
            }
        }
        state.begin(tokens);
        for &t in tokens {
            state::push_token(&mut state.s.prev, t);
        }
        let key = sized(&mut s.b, n * width);
        w.key.mul(pool, &mut s.acts, emb, key, n)?;
        let value = sized(&mut s.c, n * ne);
        w.value.mul(pool, &mut s.acts, emb, value, n)?;
        let normed = sized(&mut s.d, n * width);
        let (key, value) = (&*key, &*value);
        let nr = Out(normed.as_mut_ptr());
        // the residual takes the gated value here and the convolution, in token order, below
        each_chunk(pool, &mut res[..n * width], width, &|t, r| {
            let g = engram::gates(p, &w.w, &key[t * width..(t + 1) * width], r);
            // SAFETY: token `t` is written here only; `normed` has `n × width` values.
            let normed = unsafe { std::slice::from_raw_parts_mut(nr.at(t * width), width) };
            let mut gated = vec![0f32; ne];
            for (st, r) in r.chunks_mut(ne).enumerate() {
                for (o, &v) in gated.iter_mut().zip(&value[t * ne..(t + 1) * ne]) {
                    *o = v * g[st];
                }
                let at = st * ne..(st + 1) * ne;
                float::rms_norm(
                    &gated,
                    Some(&w.w.norm_conv[at.clone()]),
                    p.eps,
                    &mut normed[at],
                );
                float::axpy(1.0, &gated, r);
            }
        });
        state.keep(normed);
        let (h, k) = (p.history(), p.conv_kernel);
        let (normed, r) = (&*normed, Out(res.as_mut_ptr()));
        const PART: usize = 256;
        each_chunk(pool, &mut state.s.conv, PART * h.max(1), &|i, hist| {
            let c0 = i * PART;
            let c1 = (c0 + PART).min(width);
            let mut o = [0f32; PART];
            for t in 0..n {
                let o = &mut o[..c1 - c0];
                let x = &normed[t * width + c0..t * width + c1];
                engram::conv_step(p, &w.w.conv1d[c0 * k..c1 * k], hist, x, o);
                // SAFETY: these channels of token `t` are written here only, within `res`.
                let r = unsafe { std::slice::from_raw_parts_mut(r.at(t * width + c0), c1 - c0) };
                float::axpy(1.0, o, r);
            }
        });
        Ok(())
    }

    fn snapshots_supported(&self) -> bool {
        true
    }

    fn delta_net_capture(&self, s: &mut FastDeltaNetState, on: bool) -> Result<(), WeightError> {
        s.capture(on);
        Ok(())
    }

    fn delta_net_restore(&self, s: &mut FastDeltaNetState, j: usize) -> Result<bool, WeightError> {
        Ok(s.restore(self.pool(), j))
    }

    fn engram_capture(&self, s: &mut FastEngramState, on: bool) -> Result<(), WeightError> {
        s.capture(on);
        Ok(())
    }

    fn engram_restore(&self, s: &mut FastEngramState, j: usize) -> Result<bool, WeightError> {
        Ok(s.restore(j))
    }

    fn truncate_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        len: usize,
    ) -> Result<bool, WeightError> {
        if len > s.len {
            return Ok(false);
        }
        s.k.truncate(len * d.kv_dim());
        s.v.truncate(len * d.kv_dim());
        s.idx_k_raw.truncate(len * d.idx_head_dim);
        s.pooled.truncate(len / d.kpool * d.idx_head_dim);
        s.len = len;
        Ok(true)
    }

    fn save_delta_net(&self, s: &FastDeltaNetState) -> Result<Vec<f32>, WeightError> {
        self.r.save_delta_net(s)
    }

    fn load_delta_net(&self, s: &mut FastDeltaNetState, data: &[f32]) -> Result<(), WeightError> {
        s.forget();
        self.r.load_delta_net(&mut s.s, data)
    }

    fn copy_delta_net(
        &self,
        dst: &mut FastDeltaNetState,
        src: &FastDeltaNetState,
    ) -> Result<(), WeightError> {
        dst.forget();
        self.r.copy_delta_net(&mut dst.s, src)
    }

    fn mark_attention(&self, d: &QsaDims, s: &QsaCache) -> Result<AttentionMark, WeightError> {
        self.r.mark_attention(d, s)
    }

    fn rewind_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        m: &AttentionMark,
    ) -> Result<(), WeightError> {
        self.r.rewind_attention(d, s, m)
    }

    fn export_attention(
        &self,
        d: &QsaDims,
        s: &QsaCache,
        from: usize,
        to: usize,
    ) -> Result<Vec<u8>, WeightError> {
        self.r.export_attention(d, s, from, to)
    }

    fn import_attention(
        &self,
        d: &QsaDims,
        s: &mut QsaCache,
        from: usize,
        data: &[u8],
    ) -> Result<(), WeightError> {
        self.r.import_attention(d, s, from, data)
    }

    fn save_engram(&self, s: &FastEngramState) -> Result<EngramMark, WeightError> {
        self.r.save_engram(s)
    }

    fn load_engram(&self, s: &mut FastEngramState, m: &EngramMark) -> Result<(), WeightError> {
        s.forget();
        self.r.load_engram(&mut s.s, m)
    }
}

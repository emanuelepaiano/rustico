//! Weight matrices of [`super::FastCpuBackend`]: products on the GGUF blocks as stored.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustico_backend::QTensor;
use rustico_gguf::GgmlType;
use rustico_quant::QK_K;

use crate::kernels::experts::{Out, prefetch};
use crate::kernels::mxfp4::{BLOCK, BlockQ8, Dot, quantize_q8};
use crate::kernels::{BlockQ8K, DotFn, DotMultiFn, dot_fn, dot_multi_fn, float, q8, quantize_q8k};
use crate::reference::{Matrix, WeightError};
use crate::threads::ThreadPool;

/// How the rows of a type are multiplied.
#[derive(Clone, Copy)]
enum Kernel {
    /// Activations in Q8_K (the K and IQ types).
    K(DotFn, Option<DotMultiFn>),
    /// Activations in Q8_0: `(single-row, 4-row decode, multi-token prefill)`.
    Q8(Dot, Option<q8::Dot4>, Option<q8::DotMulti>),
    Bf16,
    F32,
    /// Any other type: the row is dequantized, then multiplied in f32.
    Dequantize,
}

pub struct FastMatrix<'m> {
    pub(super) m: Matrix<'m>,
    data: Cow<'m, [u8]>,
    row_bytes: usize,
    kernel: Kernel,
}

/// Quantized activations, kept between calls.
#[derive(Default)]
pub struct Activations {
    k: Vec<BlockQ8K>,
    q8: Vec<BlockQ8>,
}

/// Calls `f(i)` for every `i` in `0..n` on the threads of the pool, each taking the next free one;
/// without a pool, on this thread.
pub fn each<'p>(pool: impl Into<Option<&'p ThreadPool>>, n: usize, f: &(dyn Fn(usize) + Sync)) {
    let pool = match pool.into() {
        Some(p) if n > 1 => p,
        _ => return (0..n).for_each(f),
    };
    let next = AtomicUsize::new(0);
    pool.run(&|_, _| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    });
}

/// [`each`] with `f(i, chunk i of data)`, chunks of `len` values.
pub fn each_chunk<'p, T: Send>(
    pool: impl Into<Option<&'p ThreadPool>>,
    data: &mut [T],
    len: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    let (total, p) = (data.len(), Out(data.as_mut_ptr()));
    each(pool, total.div_ceil(len), &|i| {
        let start = i * len;
        // SAFETY: `each` hands out every `i` once and the chunks do not overlap; `data` stays
        // borrowed until `each` returns.
        let c = unsafe { std::slice::from_raw_parts_mut(p.at(start), len.min(total - start)) };
        f(i, c)
    });
}

/// f32 weights as BF16, when no bit is lost: checkpoints published in BF16 keep some tensors in
/// F32, and half the bytes is half the time to read them.
fn halved(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 2);
    for v in data.chunks_exact(4) {
        if v[0] | v[1] != 0 {
            return None;
        }
        out.extend_from_slice(&v[2..]);
    }
    Some(out)
}

/// Rows of a tile, the unit of work of a thread.
const TILE: usize = 32;
/// Tokens multiplied with a tile before the next ones: their activations stay in the L1
/// cache, the rows of the tile in the L2.
const TOKENS: usize = 8;
/// Weights × tokens below which a product stays on the calling thread: waking the others costs more.
const SERIAL: usize = 1 << 15;

impl<'m> FastMatrix<'m> {
    pub fn new(t: &QTensor<'m>) -> Result<Self, WeightError> {
        let m = Matrix::from_view(t)?;
        let kernel = if t.cols.is_multiple_of(QK_K)
            && let Some(f) = dot_fn(t.ty)
        {
            Kernel::K(f, dot_multi_fn(t.ty))
        } else if let Some(f) = q8::dot_fn(t.ty) {
            Kernel::Q8(f, q8::dot4_fn(t.ty), q8::dot_multi_fn(t.ty))
        } else {
            match t.ty {
                GgmlType::BF16 => Kernel::Bf16,
                GgmlType::F32 => Kernel::F32,
                _ => Kernel::Dequantize,
            }
        };
        let mut w = Self {
            m,
            data: Cow::Borrowed(t.data()),
            row_bytes: t.row_bytes(),
            kernel,
        };
        if let (Kernel::F32, Some(half)) = (kernel, halved(t.data())) {
            w.data = Cow::Owned(half);
            w.row_bytes /= 2;
            w.kernel = Kernel::Bf16;
        }
        Ok(w)
    }

    pub fn rows(&self) -> usize {
        self.m.rows
    }

    pub fn cols(&self) -> usize {
        self.m.cols
    }

    /// `y[t] = W · x[t]` for `n` tokens. The rows are read once for all the tokens, so with
    /// weights larger than the caches a batch costs little more than one token. Without a pool it
    /// runs on this thread, to be called from one.
    pub fn mul<'p>(
        &self,
        pool: impl Into<Option<&'p ThreadPool>>,
        acts: &mut Activations,
        x: &[f32],
        y: &mut [f32],
        n: usize,
    ) -> Result<(), WeightError> {
        let pool = pool.into();
        let (cols, rows) = (self.cols(), self.rows());
        let (x, y) = (&x[..n * cols], &mut y[..n * rows]);
        match self.kernel {
            Kernel::K(..) => {
                let b = cols / QK_K;
                acts.k.resize(n * b, BlockQ8K::default());
                each_chunk(pool, &mut acts.k, TOKENS * b, &|i, out| {
                    let from = i * TOKENS * cols;
                    quantize_q8k(&x[from..from + out.len() * QK_K], out)
                });
            }
            Kernel::Q8(..) => {
                let b = cols / BLOCK;
                acts.q8.resize(n * b, BlockQ8::default());
                each_chunk(pool, &mut acts.q8, TOKENS * b, &|i, out| {
                    let from = i * TOKENS * cols;
                    quantize_q8(&x[from..from + out.len() * BLOCK], out)
                });
            }
            _ => {}
        }
        let out = Out(y.as_mut_ptr());
        let failed = AtomicUsize::new(usize::MAX);
        let acts = &*acts;
        let tile = |i: usize| {
            let from = i * TILE;
            let to = (from + TILE).min(rows);
            // SAFETY: a tile owns its rows of every token, and `y` holds `n × rows` values.
            let set = |t: usize, r: usize, v: f32| unsafe { *out.at(t * rows + r) = v };
            let mut t0 = 0;
            while t0 < n {
                let t1 = (t0 + TOKENS).min(n);
                if self.tile(acts, x, from..to, t0..t1, &set).is_err() {
                    failed.store(from, Ordering::Relaxed);
                }
                t0 = t1;
            }
        };
        let tiles = rows.div_ceil(TILE);
        if rows * cols * n < SERIAL {
            (0..tiles).for_each(tile);
        } else {
            each(pool, tiles, &tile);
        }
        match failed.into_inner() {
            usize::MAX => Ok(()),
            r => self.m.row(r, &mut vec![0.0; cols]),
        }
    }

    fn tile(
        &self,
        acts: &Activations,
        x: &[f32],
        rows: std::ops::Range<usize>,
        tokens: std::ops::Range<usize>,
        set: &impl Fn(usize, usize, f32),
    ) -> Result<(), WeightError> {
        let cols = self.cols();
        let xs = |t: usize| &x[t * cols..(t + 1) * cols];
        let mut buf = match self.kernel {
            Kernel::Dequantize => vec![0f32; cols],
            _ => Vec::new(),
        };
        if let Kernel::Q8(f, Some(f4), _) = self.kernel
            && tokens.len() == 1
        {
            let t = tokens.start;
            let b = cols / BLOCK;
            let y = &acts.q8[t * b..(t + 1) * b];
            let mut r = rows.start;
            while r + 4 <= rows.end {
                if let Some(next) = self
                    .data
                    .get((r + 4) * self.row_bytes..(r + 8) * self.row_bytes)
                {
                    prefetch(next);
                }
                let vals = f4(&self.data[r * self.row_bytes..(r + 4) * self.row_bytes], y);
                for (i, v) in vals.into_iter().enumerate() {
                    set(t, r + i, v);
                }
                r += 4;
            }
            for r in r..rows.end {
                set(
                    t,
                    r,
                    f(&self.data[r * self.row_bytes..(r + 1) * self.row_bytes], y),
                );
            }
            return Ok(());
        }
        for r in rows {
            let row = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
            if tokens.start == 0
                && let Some(next) = self
                    .data
                    .get((r + 2) * self.row_bytes..(r + 3) * self.row_bytes)
            {
                prefetch(next);
            }
            match self.kernel {
                Kernel::K(f, many) => {
                    let b = cols / QK_K;
                    let ys = |t: usize| &acts.k[t * b..(t + 1) * b];
                    let mut t = tokens.start;
                    if let Some(many) = many {
                        while t < tokens.end {
                            let k = (tokens.end - t).min(8);
                            let mut yk: [&[BlockQ8K]; 8] = [&[]; 8];
                            let mut o = [0f32; 8];
                            for (j, y) in yk[..k].iter_mut().enumerate() {
                                *y = ys(t + j);
                            }
                            many(row, &yk[..k], &mut o[..k]);
                            for (j, &v) in o[..k].iter().enumerate() {
                                set(t + j, r, v);
                            }
                            t += k;
                        }
                    }
                    for t in t..tokens.end {
                        set(t, r, f(row, ys(t)));
                    }
                }
                Kernel::Q8(f, _, many) => {
                    let b = cols / BLOCK;
                    let ys = |t: usize| &acts.q8[t * b..(t + 1) * b];
                    let mut t = tokens.start;
                    if let Some(many) = many {
                        while t < tokens.end {
                            let k = (tokens.end - t).min(8);
                            let mut yk: [&[BlockQ8]; 8] = [&[]; 8];
                            let mut o = [0f32; 8];
                            for (j, y) in yk[..k].iter_mut().enumerate() {
                                *y = ys(t + j);
                            }
                            many(row, &yk[..k], &mut o[..k]);
                            for (j, &v) in o[..k].iter().enumerate() {
                                set(t + j, r, v);
                            }
                            t += k;
                        }
                    }
                    for t in t..tokens.end {
                        set(t, r, f(row, ys(t)));
                    }
                }
                Kernel::Bf16 => {
                    let mut t = tokens.start;
                    while t < tokens.end {
                        let k = (tokens.end - t).min(8);
                        if k >= 2 {
                            let mut xk: [&[f32]; 8] = [&[]; 8];
                            let mut o = [0f32; 8];
                            for (j, xm) in xk[..k].iter_mut().enumerate() {
                                *xm = xs(t + j);
                            }
                            float::dot_bf16_multi(row, &xk[..k], &mut o[..k]);
                            for (j, &v) in o[..k].iter().enumerate() {
                                set(t + j, r, v);
                            }
                        } else {
                            set(t, r, float::dot_bf16(row, xs(t)));
                        }
                        t += k;
                    }
                }
                Kernel::F32 => {
                    for t in tokens.clone() {
                        set(t, r, float::dot_f32_bytes(row, xs(t)));
                    }
                }
                Kernel::Dequantize => {
                    self.m.row(r, &mut buf)?;
                    for t in tokens.clone() {
                        set(t, r, float::dot(&buf, xs(t)));
                    }
                }
            }
        }
        Ok(())
    }
}

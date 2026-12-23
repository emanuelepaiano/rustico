//! Scalar f32 reference implementation of the model's building blocks (M2).
//!
//! Slow on purpose: every optimized CPU/CUDA kernel is tested against these functions, which in
//! turn are tested against llama.cpp activations (`tests/golden_blocks.rs`). Semantics follow
//! ggml's CPU ops (`ggml/src/ggml-cpu/ops.cpp`, llama.cpp MIT, commit 5c28615b8), including the
//! order of float operations where it is cheap to keep (RMSNorm sum in f64, RoPE angle
//! recurrence), so the differences stay at rounding level.

pub mod deltanet;
pub mod dflash;
pub mod engram;
pub mod ggml_round;
pub mod hc;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod nemochonk;
pub mod qsa;

use rustico_gguf::{GgmlType, GgufModel};
use rustico_quant::{QuantError, dequantize};

/// `y = x * w / sqrt(mean(x²) + eps)` over one row (`ggml_rms_norm` then `ggml_mul`).
/// `w` has the length of `x`; pass `None` for a plain RMSNorm.
pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32, y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let sum: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    match w {
        Some(w) => {
            for ((y, &x), &w) in y.iter_mut().zip(x).zip(w) {
                *y = x * scale * w;
            }
        }
        None => {
            for (y, &x) in y.iter_mut().zip(x) {
                *y = x * scale;
            }
        }
    }
}

/// RMSNorm applied independently to consecutive groups of `group` values (one per head or
/// per hyper-connection stream), with a weight spanning either one group or the whole row.
pub fn rms_norm_groups(x: &[f32], w: &[f32], group: usize, eps: f32, y: &mut [f32]) {
    assert_eq!(x.len() % group, 0);
    assert!(w.len() == group || w.len() == x.len());
    for (g, (xg, yg)) in x.chunks(group).zip(y.chunks_mut(group)).enumerate() {
        let wg = if w.len() == group {
            w
        } else {
            &w[g * group..(g + 1) * group]
        };
        rms_norm(xg, Some(wg), eps, yg);
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub use rustico_backend::blocks::Rope;
use rustico_backend::{QTensor, ViewError};

/// The rotary embedding computed as ggml does.
pub trait RopeExt {
    /// cos/sin for each rotation pair of a token at positions `pos` (t, h, w, e); for text all
    /// four are the token index. Mirrors `ggml_mrope_cache_init` / `ggml_rope_cache_init`.
    fn cache(&self, pos: [i32; 4], out: &mut Vec<(f32, f32)>);
    /// Rotates every head of `x` (`n_head × head_dim`, NeoX pairing: i with i + n_dims/2).
    fn apply(&self, x: &mut [f32], head_dim: usize, cache: &[(f32, f32)]);
}

impl RopeExt for Rope {
    fn cache(&self, pos: [i32; 4], out: &mut Vec<(f32, f32)>) {
        out.clear();
        let theta_scale = self.freq_base.powf(-2.0 / self.n_dims as f32);
        let s = self.sections.map(|v| v as usize);
        let sect_dims: usize = s.iter().sum();
        let mrope = sect_dims > 0;
        let mut theta = pos.map(|p| p as f32);
        for i in 0..self.n_dims / 2 {
            let t = if !mrope {
                theta[0]
            } else {
                let sector = i % sect_dims;
                if self.interleaved {
                    match sector % 3 {
                        1 if sector < 3 * s[1] => theta[1],
                        2 if sector < 3 * s[2] => theta[2],
                        0 if sector < 3 * s[0] => theta[0],
                        _ => theta[3],
                    }
                } else if sector < s[0] {
                    theta[0]
                } else if sector < s[0] + s[1] {
                    theta[1]
                } else if sector < s[0] + s[1] + s[2] {
                    theta[2]
                } else {
                    theta[3]
                }
            };
            out.push((t.cos(), t.sin()));
            for th in &mut theta {
                *th *= theta_scale;
            }
        }
    }

    fn apply(&self, x: &mut [f32], head_dim: usize, cache: &[(f32, f32)]) {
        let half = self.n_dims / 2;
        assert_eq!(cache.len(), half);
        assert!(self.n_dims <= head_dim && x.len().is_multiple_of(head_dim));
        for h in x.chunks_mut(head_dim) {
            for (i, &(c, s)) in cache.iter().enumerate() {
                let (x0, x1) = (h[i], h[i + half]);
                h[i] = x0 * c - x1 * s;
                h[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

/// A 2-D weight `[cols (input), rows (output)]` as stored in GGUF, any supported block type.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    data: &'a [u8],
    row_bytes: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum WeightError {
    #[error("tensor {0} not found")]
    Missing(String),
    #[error("tensor {name}: {msg}")]
    Shape { name: String, msg: String },
    #[error(transparent)]
    Quant(#[from] QuantError),
}

impl From<ViewError> for WeightError {
    fn from(e: ViewError) -> Self {
        match e {
            ViewError::Missing(n) => Self::Missing(n),
            ViewError::Shape { name, msg } => Self::Shape { name, msg },
        }
    }
}

impl<'a> Matrix<'a> {
    pub fn new(
        ty: GgmlType,
        cols: usize,
        rows: usize,
        data: &'a [u8],
    ) -> Result<Self, WeightError> {
        let row_bytes = ty
            .row_bytes(cols as u64)
            .ok_or_else(|| WeightError::Shape {
                name: String::new(),
                msg: format!("{cols} columns not a multiple of the {} block", ty.name()),
            })? as usize;
        if data.len() != row_bytes * rows {
            return Err(WeightError::Shape {
                name: String::new(),
                msg: format!("{} bytes for {rows}×{row_bytes}", data.len()),
            });
        }
        Ok(Self {
            ty,
            cols,
            rows,
            data,
            row_bytes,
        })
    }

    /// A 1-D or 2-D view (1-D tensors are one row).
    pub fn from_view(v: &QTensor<'a>) -> Result<Self, WeightError> {
        if v.n != 1 {
            return Err(WeightError::Shape {
                name: v.name.into(),
                msg: format!("expected 1 or 2 dims, got {} matrices", v.n),
            });
        }
        Ok(Self {
            ty: v.ty,
            cols: v.cols,
            rows: v.rows,
            data: v.data(),
            row_bytes: v.row_bytes(),
        })
    }

    /// The matrices of a 3-D view (e.g. the routed experts).
    pub fn stack_from_view(v: &QTensor<'a>) -> Result<Vec<Self>, WeightError> {
        (0..v.n).map(|i| Self::from_view(&v.matrix(i))).collect()
    }

    /// The tensor `name` of `model`; 1-D tensors are one row.
    pub fn from_model(model: &'a GgufModel, name: &str) -> Result<Self, WeightError> {
        let t = model
            .tensor(name)
            .ok_or_else(|| WeightError::Missing(name.into()))?;
        let data = model
            .tensor_data(name)
            .ok_or_else(|| WeightError::Missing(name.into()))?;
        let (cols, rows) = match t.dims.as_slice() {
            [c] => (*c as usize, 1),
            [c, r] => (*c as usize, *r as usize),
            d => {
                return Err(WeightError::Shape {
                    name: name.into(),
                    msg: format!("expected 1 or 2 dims, got {d:?}"),
                });
            }
        };
        Self::new(t.ty, cols, rows, data).map_err(|e| match e {
            WeightError::Shape { msg, .. } => WeightError::Shape {
                name: name.into(),
                msg,
            },
            e => e,
        })
    }

    /// The 3-D tensor `name` (`[cols, rows, n]`, e.g. the routed experts) as `n` matrices.
    pub fn stack_from_model(model: &'a GgufModel, name: &str) -> Result<Vec<Self>, WeightError> {
        let t = model
            .tensor(name)
            .ok_or_else(|| WeightError::Missing(name.into()))?;
        let data = model
            .tensor_data(name)
            .ok_or_else(|| WeightError::Missing(name.into()))?;
        let [c, r, n] = t.dims.as_slice() else {
            return Err(WeightError::Shape {
                name: name.into(),
                msg: format!("expected 3 dims, got {:?}", t.dims),
            });
        };
        let (c, r, n) = (*c as usize, *r as usize, *n as usize);
        let whole = Self::new(t.ty, c, r * n, data).map_err(|e| match e {
            WeightError::Shape { msg, .. } => WeightError::Shape {
                name: name.into(),
                msg,
            },
            e => e,
        })?;
        let stride = whole.row_bytes * r;
        Ok((0..n)
            .map(|i| Self {
                rows: r,
                data: &data[i * stride..(i + 1) * stride],
                ..whole
            })
            .collect())
    }

    /// Dequantizes row `r` into `out` (length `cols`).
    pub fn row(&self, r: usize, out: &mut [f32]) -> Result<(), WeightError> {
        let b = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
        Ok(dequantize(self.ty, b, out)?)
    }

    /// The whole matrix as f32 (rows × cols).
    pub fn to_f32(&self) -> Result<Vec<f32>, WeightError> {
        let mut v = vec![0.0; self.rows * self.cols];
        for (r, out) in v.chunks_mut(self.cols).enumerate() {
            self.row(r, out)?;
        }
        Ok(v)
    }

    /// `y[r] = Σ_c W[r][c] · x[c]`, accumulated in f64.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) -> Result<(), WeightError> {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let rounded = if ggml_round::enabled() {
            ggml_round::for_weight(self.ty, x)
        } else {
            None
        };
        let x = rounded.as_deref().unwrap_or(x);
        let threads = threads();
        if threads > 1 && self.rows * self.cols >= PARALLEL_MIN {
            // rows are independent: splitting them does not change any result
            let chunk = self.rows.div_ceil(threads);
            return std::thread::scope(|sc| {
                let parts: Vec<_> = y
                    .chunks_mut(chunk)
                    .enumerate()
                    .map(|(i, y)| sc.spawn(move || self.rows_dot(i * chunk, x, y)))
                    .collect();
                parts.into_iter().try_for_each(|p| p.join().unwrap())
            });
        }
        self.rows_dot(0, x, y)
    }

    /// `y[i] = W[first + i] · x`.
    fn rows_dot(&self, first: usize, x: &[f32], y: &mut [f32]) -> Result<(), WeightError> {
        let mut w = vec![0.0f32; self.cols];
        for (i, y) in y.iter_mut().enumerate() {
            self.row(first + i, &mut w)?;
            *y = w
                .iter()
                .zip(x)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32;
        }
        Ok(())
    }
}

/// Matrices with fewer weights run on the calling thread.
const PARALLEL_MIN: usize = 1 << 20;

static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// Threads [`Matrix::matvec`] splits large matrices over (default 1). Results do not depend on it.
pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

pub fn threads() -> usize {
    THREADS.load(std::sync::atomic::Ordering::Relaxed)
}

/// SwiGLU FFN: `down · (silu(gate · x) ⊙ (up · x))` (llama.cpp `LLM_FFN_SILU` + `LLM_FFN_PAR`).
pub fn swiglu_ffn(
    x: &[f32],
    up: &Matrix,
    gate: &Matrix,
    down: &Matrix,
    y: &mut [f32],
) -> Result<(), WeightError> {
    let mut u = vec![0.0; up.rows];
    let mut g = vec![0.0; gate.rows];
    up.matvec(x, &mut u)?;
    gate.matvec(x, &mut g)?;
    for (g, u) in g.iter_mut().zip(&u) {
        *g = silu(*g) * u;
    }
    down.matvec(&g, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_matvec_equals_serial() {
        let (cols, rows) = (1024, 1031); // above PARALLEL_MIN, rows not a multiple of the threads
        let w: Vec<f32> = (0..cols * rows)
            .map(|i| ((i * 7919) % 1013) as f32 / 1013.0 - 0.5)
            .collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let m = Matrix::new(GgmlType::F32, cols, rows, &bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32).sin()).collect();
        let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
        let mut serial = vec![0.0; rows];
        m.rows_dot(0, &x, &mut serial).unwrap();
        set_threads(5);
        m.matvec(&x, &mut a).unwrap();
        set_threads(16);
        m.matvec(&x, &mut b).unwrap();
        set_threads(1);
        assert_eq!(a, serial);
        assert_eq!(b, serial);
    }

    #[test]
    fn rms_norm_unit_rms() {
        let x = [3.0, -4.0, 0.0, 0.0];
        let mut y = [0.0; 4];
        rms_norm(&x, None, 0.0, &mut y);
        // rms = sqrt(25/4) = 2.5
        assert_eq!(y, [1.2, -1.6, 0.0, 0.0]);
        let w = [1.0, 2.0, 3.0, 4.0];
        rms_norm(&x, Some(&w), 0.0, &mut y);
        assert_eq!(y, [1.2, -3.2, 0.0, 0.0]);
    }

    #[test]
    fn rms_norm_groups_per_head() {
        let x = [1.0, 1.0, 2.0, 2.0];
        let mut y = [0.0; 4];
        rms_norm_groups(&x, &[1.0, 1.0], 2, 0.0, &mut y);
        assert_eq!(y, [1.0; 4]);
    }

    #[test]
    fn rope_position_zero_is_identity_and_norm_preserving() {
        let r = Rope {
            n_dims: 8,
            freq_base: 10000.0,
            sections: [0; 4],
            interleaved: false,
        };
        let mut c = Vec::new();
        r.cache([0; 4], &mut c);
        let x0: Vec<f32> = (0..12).map(|i| i as f32 - 5.0).collect();
        let mut x = x0.clone();
        r.apply(&mut x, 12, &c);
        assert_eq!(x, x0);
        r.cache([7, 7, 7, 7], &mut c);
        r.apply(&mut x, 12, &c);
        let n = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!((n(&x) - n(&x0)).abs() < 1e-3);
        assert_eq!(x[8..], x0[8..]); // dims past n_dims untouched
        // pair 0 rotates by exactly the position (theta_0 = p)
        let (c0, s0) = (7f32.cos(), 7f32.sin());
        assert!((x[0] - (x0[0] * c0 - x0[4] * s0)).abs() < 1e-5);
    }

    #[test]
    fn imrope_equals_neox_for_text_positions() {
        let neox = Rope {
            n_dims: 64,
            freq_base: 1e7,
            sections: [0; 4],
            interleaved: false,
        };
        let im = Rope {
            sections: [11, 11, 10, 0],
            interleaved: true,
            ..neox
        };
        let (mut a, mut b) = (Vec::new(), Vec::new());
        neox.cache([42; 4], &mut a);
        im.cache([42, 42, 42, 0], &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn matvec_and_swiglu() {
        let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let up_b = f(&[1.0, 0.0, 0.0, 1.0]);
        let gate_b = f(&[0.0, 0.0, 0.0, 0.0]);
        let down_b = f(&[2.0, 0.0, 0.0, 2.0]);
        let up = Matrix::new(GgmlType::F32, 2, 2, &up_b).unwrap();
        let gate = Matrix::new(GgmlType::F32, 2, 2, &gate_b).unwrap();
        let down = Matrix::new(GgmlType::F32, 2, 2, &down_b).unwrap();
        let mut y = [0.0; 2];
        up.matvec(&[3.0, 4.0], &mut y).unwrap();
        assert_eq!(y, [3.0, 4.0]);
        // silu(0) = 0 → output 0
        swiglu_ffn(&[3.0, 4.0], &up, &gate, &down, &mut y).unwrap();
        assert_eq!(y, [0.0, 0.0]);
        assert!(Matrix::new(GgmlType::F32, 2, 3, &up_b).is_err());
    }
}

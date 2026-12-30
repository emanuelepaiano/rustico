//! Universal GPU/CPU forward engines built directly on [`rustico_backend::Backend`].
//!
//! Every weight matrix (`wq`, `wk`, `wv`, `wo`, FFN, routed experts, ShortConv projections,
//! `lm_head`, Inkling2 loop controllers) is prepared once on the device via
//! [`Backend::prepare_matrix`] and executed via [`Backend::matmul`], so every architecture here
//! runs automatically on **SYCL (Intel Arc B60)**, **CUDA (RTX 3060)**, **Vulkan**, and **CPU**
//! without modifying a single line of the `qwen4exp` or `nemochonk` hot paths.

pub mod dense;
pub mod inkling2;
pub mod lfm2;
pub mod moe;
pub mod qwen35moe;

use rustico_backend::{Backend, QTensor, ViewError};
use rustico_gguf::{GgmlType, GgufModel};

use crate::moe_arch::RouterKind;

#[derive(Debug, thiserror::Error)]
pub enum UniversalError<E: std::error::Error + Send + Sync + 'static> {
    #[error(transparent)]
    View(#[from] ViewError),
    #[error("backend error: {0}")]
    Backend(E),
    #[error("context full: {pos} + {add} > {max_ctx}")]
    ContextFull {
        pos: usize,
        add: usize,
        max_ctx: usize,
    },
    #[error("unsupported tensor type {ty} for {name}")]
    UnsupportedType { name: String, ty: String },
    #[error("invalid state: {0}")]
    Invalid(String),
}

pub(crate) fn load_matrix<'m, B: Backend + 'm>(
    backend: &B,
    m: &'m GgufModel,
    name: &str,
) -> Result<(B::Matrix<'m>, usize, usize), UniversalError<B::Error>> {
    let qt = QTensor::from_model(m, name)?;
    let (cols, rows) = (qt.cols, qt.rows);
    let mat = backend
        .prepare_matrix(&qt)
        .map_err(UniversalError::Backend)?;
    Ok((mat, cols, rows))
}

#[allow(clippy::type_complexity)]
pub(crate) fn load_expert_matrices<'m, B: Backend + 'm>(
    backend: &B,
    m: &'m GgufModel,
    name: &str,
) -> Result<(Vec<B::Matrix<'m>>, usize, usize), UniversalError<B::Error>> {
    let qt = QTensor::from_model(m, name)?;
    let (cols, rows, n) = (qt.cols, qt.rows, qt.n);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let slice = qt.matrix(i);
        out.push(
            backend
                .prepare_matrix(&slice)
                .map_err(UniversalError::Backend)?,
        );
    }
    Ok((out, cols, rows))
}

pub(crate) fn load_f32_tensor<E: std::error::Error + Send + Sync + 'static>(
    m: &GgufModel,
    name: &str,
) -> Result<Vec<f32>, UniversalError<E>> {
    let qt = QTensor::from_model(m, name)?;
    let bytes = qt.data();
    let n = qt.len();
    match qt.ty {
        GgmlType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        GgmlType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(n);
            for c in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity(n);
            for blk in bytes.chunks_exact(34) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(d * (q as i8) as f32);
                }
            }
            Ok(out)
        }
        other => Err(UniversalError::UnsupportedType {
            name: name.to_owned(),
            ty: other.name().to_owned(),
        }),
    }
}

pub(crate) fn load_f32_opt<E: std::error::Error + Send + Sync + 'static>(
    m: &GgufModel,
    name: &str,
) -> Result<Option<Vec<f32>>, UniversalError<E>> {
    if m.tensor(name).is_none() {
        return Ok(None);
    }
    load_f32_tensor(m, name).map(Some)
}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let e = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | e | (mant << 13))
}

/// Reusable device scratch buffers so decode performs zero device allocs and can enqueue
/// multiple matmuls back-to-back before synchronizing on a single packed download.
pub(crate) struct DeviceScratch<B: Backend> {
    in_buf: B::Buffer,
    in_cap: usize,
    out_buf: B::Buffer,
    out_cap: usize,
    extra_in: Vec<(B::Buffer, usize)>,
    extra_out: Vec<(B::Buffer, usize)>,
    host_packed: Vec<f32>,
}

impl<B: Backend> DeviceScratch<B> {
    pub fn new(
        backend: &B,
        in_cap: usize,
        out_cap: usize,
    ) -> Result<Self, UniversalError<B::Error>> {
        let in_cap = in_cap.max(1);
        let out_cap = out_cap.max(1);
        Ok(Self {
            in_buf: backend.alloc(in_cap).map_err(UniversalError::Backend)?,
            in_cap,
            out_buf: backend.alloc(out_cap).map_err(UniversalError::Backend)?,
            out_cap,
            extra_in: Vec::new(),
            extra_out: Vec::new(),
            host_packed: Vec::new(),
        })
    }

    pub fn ensure_in(&mut self, backend: &B, len: usize) -> Result<(), UniversalError<B::Error>> {
        if len > self.in_cap {
            self.in_buf = backend.alloc(len).map_err(UniversalError::Backend)?;
            self.in_cap = len;
        }
        Ok(())
    }

    pub fn ensure_out(&mut self, backend: &B, len: usize) -> Result<(), UniversalError<B::Error>> {
        if len > self.out_cap {
            self.out_buf = backend.alloc(len).map_err(UniversalError::Backend)?;
            self.out_cap = len;
        }
        Ok(())
    }

    fn ensure_extra_in(
        &mut self,
        backend: &B,
        idx: usize,
        len: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        while self.extra_in.len() <= idx {
            let cap = len.max(1);
            let b = backend.alloc(cap).map_err(UniversalError::Backend)?;
            self.extra_in.push((b, cap));
        }
        if len > self.extra_in[idx].1 {
            self.extra_in[idx] = (backend.alloc(len).map_err(UniversalError::Backend)?, len);
        }
        Ok(())
    }

    fn ensure_extra_out(
        &mut self,
        backend: &B,
        idx: usize,
        len: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        while self.extra_out.len() <= idx {
            let cap = len.max(1);
            let b = backend.alloc(cap).map_err(UniversalError::Backend)?;
            self.extra_out.push((b, cap));
        }
        if len > self.extra_out[idx].1 {
            self.extra_out[idx] = (backend.alloc(len).map_err(UniversalError::Backend)?, len);
        }
        Ok(())
    }

    /// Runs `y = W x` on `backend` (`n` rows) using pre-allocated device buffers.
    pub fn matmul(
        &mut self,
        backend: &B,
        w: &B::Matrix<'_>,
        x: &[f32],
        y: &mut [f32],
        n: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        self.ensure_in(backend, x.len())?;
        self.ensure_out(backend, y.len())?;
        backend
            .upload(x, &mut self.in_buf)
            .map_err(UniversalError::Backend)?;
        backend
            .matmul(w, &self.in_buf, &mut self.out_buf, n)
            .map_err(UniversalError::Backend)?;
        backend
            .download(&self.out_buf, y)
            .map_err(UniversalError::Backend)?;
        Ok(())
    }

    /// Uploads `x` once, enqueues `y_i = W_i x` for every `(W_i, y_i)` back-to-back on the GPU,
    /// packs all outputs into `out_buf` on-device via `copy_rows`, and performs a **single** D2H
    /// download (1 host↔GPU sync instead of `outputs.len()`).
    pub fn matmul_shared_in(
        &mut self,
        backend: &B,
        x: &[f32],
        outputs: &mut [(&B::Matrix<'_>, &mut [f32])],
        n: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        if outputs.is_empty() {
            return Ok(());
        }
        if outputs.len() == 1 {
            return self.matmul(backend, outputs[0].0, x, outputs[0].1, n);
        }
        self.ensure_in(backend, x.len())?;
        let mut total = 0usize;
        for (i, (_, y)) in outputs.iter().enumerate() {
            self.ensure_extra_out(backend, i, y.len())?;
            total += y.len();
        }
        self.ensure_out(backend, total)?;
        backend
            .upload(x, &mut self.in_buf)
            .map_err(UniversalError::Backend)?;
        let mut off = 0usize;
        for (i, (w, y)) in outputs.iter().enumerate() {
            backend
                .matmul(w, &self.in_buf, &mut self.extra_out[i].0, n)
                .map_err(UniversalError::Backend)?;
            backend
                .copy_rows(&self.extra_out[i].0, 0, &mut self.out_buf, off, y.len(), 1)
                .map_err(UniversalError::Backend)?;
            off += y.len();
        }
        if self.host_packed.len() < total {
            self.host_packed.resize(total, 0.0);
        }
        backend
            .download(&self.out_buf, &mut self.host_packed[..total])
            .map_err(UniversalError::Backend)?;
        let mut off = 0usize;
        for (_, y) in outputs.iter_mut() {
            let len = y.len();
            y.copy_from_slice(&self.host_packed[off..off + len]);
            off += len;
        }
        Ok(())
    }

    /// Uploads all `x_i`, enqueues all `y_i = W_i x_i` back-to-back on the GPU, packs all
    /// outputs into `out_buf` on-device via `copy_rows`, and performs a **single** D2H download.
    pub fn matmul_batch(
        &mut self,
        backend: &B,
        ops: &mut [(&B::Matrix<'_>, &[f32], &mut [f32])],
        n: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.matmul(backend, ops[0].0, ops[0].1, ops[0].2, n);
        }
        let mut total = 0usize;
        for (i, (_, x, y)) in ops.iter().enumerate() {
            self.ensure_extra_in(backend, i, x.len())?;
            self.ensure_extra_out(backend, i, y.len())?;
            total += y.len();
        }
        self.ensure_out(backend, total)?;
        for (i, (_, x, _)) in ops.iter().enumerate() {
            backend
                .upload(x, &mut self.extra_in[i].0)
                .map_err(UniversalError::Backend)?;
        }
        let mut off = 0usize;
        for (i, (w, _, y)) in ops.iter().enumerate() {
            backend
                .matmul(w, &self.extra_in[i].0, &mut self.extra_out[i].0, n)
                .map_err(UniversalError::Backend)?;
            backend
                .copy_rows(&self.extra_out[i].0, 0, &mut self.out_buf, off, y.len(), 1)
                .map_err(UniversalError::Backend)?;
            off += y.len();
        }
        if self.host_packed.len() < total {
            self.host_packed.resize(total, 0.0);
        }
        backend
            .download(&self.out_buf, &mut self.host_packed[..total])
            .map_err(UniversalError::Backend)?;
        let mut off = 0usize;
        for (_, _, y) in ops.iter_mut() {
            let len = y.len();
            y.copy_from_slice(&self.host_packed[off..off + len]);
            off += len;
        }
        Ok(())
    }

    /// Runs `embed` on `backend` and downloads `tokens.len() * n_embd` floats into `out`.
    pub fn embed(
        &mut self,
        backend: &B,
        w: &B::Embedding<'_>,
        tokens: &[u32],
        out: &mut [f32],
    ) -> Result<(), UniversalError<B::Error>> {
        self.ensure_out(backend, out.len())?;
        backend
            .embed(w, tokens, &mut self.out_buf)
            .map_err(UniversalError::Backend)?;
        backend
            .download(&self.out_buf, out)
            .map_err(UniversalError::Backend)?;
        Ok(())
    }

    /// Runs native GPU `Backend::moe_ffn` (`n` rows) using pre-allocated device buffers.
    pub fn moe_ffn(
        &mut self,
        backend: &B,
        dims: &rustico_backend::blocks::MoeDims,
        w: &B::Moe<'_>,
        x: &[f32],
        y: &mut [f32],
        n: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        self.ensure_in(backend, x.len())?;
        self.ensure_out(backend, y.len())?;
        backend
            .upload(x, &mut self.in_buf)
            .map_err(UniversalError::Backend)?;
        backend
            .moe_ffn(dims, w, &self.in_buf, &mut self.out_buf, n)
            .map_err(UniversalError::Backend)?;
        backend
            .download(&self.out_buf, y)
            .map_err(UniversalError::Backend)?;
        Ok(())
    }

    /// Runs fused device `Backend::fused_moe_situ` (`n` tokens × `n_used` experts) in one GPU call.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_moe_situ(
        &mut self,
        backend: &B,
        w: &B::FusedMoe<'_>,
        x: &[f32],
        ids: &[u32],
        wts: &[f32],
        y: &mut [f32],
        n: usize,
        n_used: usize,
        beta: f32,
        lb: f32,
    ) -> Result<(), UniversalError<B::Error>> {
        self.ensure_in(backend, x.len())?;
        self.ensure_out(backend, y.len())?;
        backend
            .upload(x, &mut self.in_buf)
            .map_err(UniversalError::Backend)?;
        backend
            .fused_moe_situ(
                w,
                &self.in_buf,
                ids,
                wts,
                &mut self.out_buf,
                n,
                n_used,
                beta,
                lb,
            )
            .map_err(UniversalError::Backend)?;
        backend
            .download(&self.out_buf, y)
            .map_err(UniversalError::Backend)?;
        Ok(())
    }
}

// ---- Math helpers (pure f32, backend-neutral) --------------------------------------------------

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn rms_norm_rows(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32], dim: usize) {
    let rows = x.len() / dim;
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in src {
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((ss / dim as f64) + eps as f64).sqrt()) as f32;
        if let Some(weight) = w {
            for ((d, &s), &wi) in dst.iter_mut().zip(src).zip(weight) {
                *d = s * inv * wi;
            }
        } else {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * inv;
            }
        }
    }
}

pub(crate) fn rms_norm_inplace(x: &mut [f32], w: Option<&[f32]>, eps: f32, dim: usize) {
    let rows = x.len() / dim;
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in row.iter() {
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((ss / dim as f64) + eps as f64).sqrt()) as f32;
        if let Some(weight) = w {
            for (v, &wi) in row.iter_mut().zip(weight) {
                *v = *v * inv * wi;
            }
        } else {
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

pub(crate) fn add_bias_rows(buf: &mut [f32], bias: &[f32], rows: usize) {
    let dim = bias.len();
    for r in 0..rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

pub(crate) fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    if alpha == 1.0 {
        for (d, &s) in y.iter_mut().zip(x) {
            *d += s;
        }
    } else {
        for (d, &s) in y.iter_mut().zip(x) {
            *d += alpha * s;
        }
    }
}

pub(crate) fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

/// Inkling2 SiTU activation: `beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)`.
#[inline]
pub(crate) fn situ(gate: f32, up: f32, beta: f32, lb: f32) -> f32 {
    beta * (gate / beta).tanh() * sigmoid(gate) * lb * (up / lb).tanh()
}

/// Applies RoPE (`neox == true` for split halves, `false` for interleaved pairs) to `n_head` heads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rot_dim: usize,
    pos: f32,
    freq_base: f32,
    factors: Option<&[f32]>,
    neox: bool,
) {
    let half = rot_dim / 2;
    let inv_dim = -2.0 / (2 * half) as f32;
    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let mut freq = freq_base.powf(i as f32 * inv_dim);
            if let Some(f) = factors {
                freq /= f[i];
            }
            let (s, c) = (pos * freq).sin_cos();
            if neox {
                let a = head[i];
                let b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            } else {
                let a = head[2 * i];
                let b = head[2 * i + 1];
                head[2 * i] = a * c - b * s;
                head[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

/// Applies 3D multimodal NeoX RoPE (Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL) to `n_head`
/// heads using `(t, h, w)` positions and section lengths `sections`.
/// When `interleaved` is true (IMRoPE, Qwen3.5 / Qwen4), pairs cycle `(t, h, w)` up to `3 * s1`,
/// then `t`; otherwise sections are contiguous `[0..s0)` → `t`, `[s0..s0+s1)` → `h`,
/// `[s0+s1..s0+s1+s2)` → `w`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_mrope_neox(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rot_dim: usize,
    pos_thw: [i32; 3],
    sections: [usize; 3],
    freq_base: f32,
    factors: Option<&[f32]>,
    interleaved: bool,
) {
    let half = rot_dim / 2;
    let inv_dim = -2.0 / (2 * half) as f32;
    let [s0, s1, s2] = sections;
    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let pos = if interleaved {
                if i < s1 * 3 {
                    pos_thw[i % 3]
                } else {
                    pos_thw[0]
                }
            } else if i < s0 {
                pos_thw[0]
            } else if i < s0 + s1 {
                pos_thw[1]
            } else if i < s0 + s1 + s2 {
                pos_thw[2]
            } else {
                pos_thw[0]
            } as f32;
            let mut freq = freq_base.powf(i as f32 * inv_dim);
            if let Some(f) = factors {
                freq /= f[i];
            }
            let (s, c) = (pos * freq).sin_cos();
            let a = head[i];
            let b = head[i + half];
            head[i] = a * c - b * s;
            head[i + half] = a * s + b * c;
        }
    }
}

/// Causal GQA attention over `k_cache` / `v_cache` (`[max_ctx, n_head_kv * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_attend(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    pos: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: Option<usize>,
) {
    let kv_row = n_head_kv * head_dim;
    let group = (n_head / n_head_kv.max(1)).max(1);
    let start = match sliding_window {
        Some(w) if pos + 1 > w => pos + 1 - w,
        _ => 0,
    };
    let len = pos + 1 - start;
    let mut scores = vec![0f32; len];
    for h in 0..n_head {
        let kh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for (idx, p) in (start..=pos).enumerate() {
            let kp = &k_cache[p * kv_row + kh * head_dim..p * kv_row + (kh + 1) * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += qh[i] * kp[i];
            }
            let sc = dot * scale;
            scores[idx] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum = 0.0f32;
        for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            sum += *sc;
        }
        let inv = 1.0 / sum.max(1e-20);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for (idx, p) in (start..=pos).enumerate() {
            let w = scores[idx] * inv;
            let vp = &v_cache[p * kv_row + kh * head_dim..p * kv_row + (kh + 1) * head_dim];
            for i in 0..head_dim {
                oh[i] += w * vp[i];
            }
        }
    }
}

/// Expert routing (softmax top-k or sigmoid group-limited top-k with optional bias).
pub(crate) fn route_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    kind: RouterKind,
    k: usize,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let k = k.min(n);
    match kind {
        RouterKind::Softmax { norm_topk_prob } => {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, (v - max_v).exp()))
                .collect();
            let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
            let inv = 1.0 / sum.max(1e-20);
            for (_, p) in &mut probs {
                *p *= inv;
            }
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            probs.truncate(k);
            if norm_topk_prob {
                let s: f32 = probs.iter().map(|(_, p)| *p).sum();
                if s > 0.0 {
                    for (_, p) in &mut probs {
                        *p /= s;
                    }
                }
            }
            probs
        }
        RouterKind::Sigmoid {
            n_group,
            topk_group,
            scale,
        } => {
            let sig: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
            let biased: Vec<f32> = match bias {
                Some(b) => sig.iter().zip(b).map(|(&s, &bi)| s + bi).collect(),
                None => sig.clone(),
            };
            let g_size = (n / n_group.max(1)).max(1);
            let mut group_scores: Vec<(usize, f32)> = (0..n_group)
                .map(|g| {
                    let start = g * g_size;
                    let end = (start + g_size).min(n);
                    let mut vals: Vec<f32> = biased[start..end].to_vec();
                    vals.sort_by(|a, b| b.total_cmp(a));
                    let sc = vals.iter().take(2).sum::<f32>();
                    (g, sc)
                })
                .collect();
            group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut allowed = vec![false; n_group];
            for &(g, _) in group_scores.iter().take(topk_group) {
                allowed[g] = true;
            }
            let mut cands: Vec<(usize, f32)> = (0..n)
                .filter(|&i| allowed[(i / g_size).min(n_group.saturating_sub(1))])
                .map(|i| (i, biased[i]))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cands.truncate(k);
            let mut out: Vec<(usize, f32)> = cands.into_iter().map(|(i, _)| (i, sig[i])).collect();
            let s: f32 = out.iter().map(|(_, w)| *w).sum();
            let inv = if s > 1e-20 { scale / s } else { 0.0 };
            for (_, w) in &mut out {
                *w *= inv;
            }
            out
        }
    }
}

pub(crate) type MtpStepOut = (Vec<f32>, Vec<f32>);

/// Optional Multi-Token Prediction (MTP) draft head for `deepseek2` (DeepSeek-V3/R1, GLM-4.5-Air)
/// and `qwen35moe` (Qwen3.5 / Qwen3.6 MoE) (M22 S3).
pub(crate) struct MtpHead<'m, B: Backend + 'm> {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: B::Matrix<'m>,
    pub out_norm: Vec<f32>,
    pub ffn_norm: Option<Vec<f32>>,
    pub ffn_gate: Option<B::Matrix<'m>>,
    pub ffn_up: Option<B::Matrix<'m>>,
    pub ffn_down: Option<B::Matrix<'m>>,
    pub n_ff: usize,
}

impl<'m, B: Backend + 'm> MtpHead<'m, B> {
    /// Loads optional MTP tensors (`blk.{n_layer}.*` or `mtp.*`) when present in `m`.
    pub fn try_load(
        backend: &B,
        m: &'m GgufModel,
        n_layer: usize,
        n_embd: usize,
        default_out_norm: &[f32],
    ) -> Result<Option<Self>, UniversalError<B::Error>> {
        let blk = |s: &str| format!("blk.{n_layer}.{s}");
        let (en_name, hn_name, eh_name, on_name) = if m.tensor(&blk("eh_proj.weight")).is_some() {
            (
                blk("enorm.weight"),
                blk("hnorm.weight"),
                blk("eh_proj.weight"),
                blk("shared_head_norm.weight"),
            )
        } else if m.tensor("mtp.fc.weight").is_some() {
            (
                "mtp.pre_fc_norm_embedding.weight".to_owned(),
                "mtp.pre_fc_norm_hidden.weight".to_owned(),
                "mtp.fc.weight".to_owned(),
                "mtp.norm.weight".to_owned(),
            )
        } else {
            return Ok(None);
        };
        let enorm = load_f32_tensor(m, &en_name)?;
        let hnorm = load_f32_tensor(m, &hn_name)?;
        let (eh_proj, cols, rows) = load_matrix(backend, m, &eh_name)?;
        if enorm.len() != n_embd || hnorm.len() != n_embd || cols != 2 * n_embd || rows != n_embd {
            return Ok(None);
        }
        let out_norm = if m.tensor(&on_name).is_some() {
            load_f32_tensor(m, &on_name)?
        } else {
            default_out_norm.to_vec()
        };
        let (ffn_norm, ffn_gate, ffn_up, ffn_down, n_ff) =
            if m.tensor(&blk("ffn_gate.weight")).is_some()
                && m.tensor(&blk("ffn_up.weight")).is_some()
                && m.tensor(&blk("ffn_down.weight")).is_some()
            {
                let fn_w = if m.tensor(&blk("ffn_norm.weight")).is_some() {
                    Some(load_f32_tensor(m, &blk("ffn_norm.weight"))?)
                } else {
                    None
                };
                let (fg, _, ff) = load_matrix(backend, m, &blk("ffn_gate.weight"))?;
                let (fu, _, _) = load_matrix(backend, m, &blk("ffn_up.weight"))?;
                let (fd, _, _) = load_matrix(backend, m, &blk("ffn_down.weight"))?;
                (fn_w, Some(fg), Some(fu), Some(fd), ff)
            } else {
                (None, None, None, None, 0)
            };
        Ok(Some(Self {
            enorm,
            hnorm,
            eh_proj,
            out_norm,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            n_ff,
        }))
    }

    /// Runs one autoregressive MTP step from `(last_hidden, tok)` and returns
    /// `(next_hidden, logits)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &self,
        backend: &B,
        scratch: &mut DeviceScratch<B>,
        embd: &B::Embedding<'m>,
        output: &B::Matrix<'m>,
        last_hidden: &[f32],
        tok: u32,
        n_vocab: usize,
        rms_eps: f32,
    ) -> Result<MtpStepOut, UniversalError<B::Error>> {
        let e = self.enorm.len();
        let mut emb = vec![0f32; e];
        scratch.embed(backend, embd, &[tok], &mut emb)?;
        let mut cat = vec![0f32; 2 * e];
        rms_norm_rows(&emb, Some(&self.enorm), rms_eps, &mut cat[..e], e);
        rms_norm_rows(last_hidden, Some(&self.hnorm), rms_eps, &mut cat[e..], e);
        let mut h = vec![0f32; e];
        scratch.matmul(backend, &self.eh_proj, &cat, &mut h, 1)?;
        if let (Some(fg), Some(fu), Some(fd)) = (&self.ffn_gate, &self.ffn_up, &self.ffn_down) {
            let mut hn = vec![0f32; e];
            rms_norm_rows(&h, self.ffn_norm.as_deref(), rms_eps, &mut hn, e);
            let mut g = vec![0f32; self.n_ff];
            let mut u = vec![0f32; self.n_ff];
            let mut o = vec![0f32; e];
            scratch.matmul(backend, fg, &hn, &mut g, 1)?;
            scratch.matmul(backend, fu, &hn, &mut u, 1)?;
            swiglu_inplace(&mut g, &u);
            scratch.matmul(backend, fd, &g, &mut o, 1)?;
            axpy(1.0, &o, &mut h);
        }
        let mut normed = vec![0f32; e];
        rms_norm_rows(&h, Some(&self.out_norm), rms_eps, &mut normed, e);
        let mut logits = vec![0f32; n_vocab];
        scratch.matmul(backend, output, &normed, &mut logits, 1)?;
        Ok((h, logits))
    }
}

#[cfg(test)]
mod mrope_tests {
    use super::*;

    #[test]
    fn mrope_diagonal_matches_1d_neox_rope_for_both_layouts() {
        let orig: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut r1d = orig.clone();
        apply_rope(&mut r1d, 2, 64, 64, 7.0, 1_000_000.0, None, true);

        let mut r_contig = orig.clone();
        apply_mrope_neox(
            &mut r_contig,
            2,
            64,
            64,
            [7, 7, 7],
            [11, 11, 10],
            1_000_000.0,
            None,
            false,
        );
        let mut r_inter = orig;
        apply_mrope_neox(
            &mut r_inter,
            2,
            64,
            64,
            [7, 7, 7],
            [11, 11, 10],
            1_000_000.0,
            None,
            true,
        );
        assert_eq!(r1d, r_contig);
        assert_eq!(r1d, r_inter);
    }

    #[test]
    fn mrope_rotates_t_h_w_sections_independently() {
        let orig: Vec<f32> = (0..64).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut out = orig.clone();
        apply_mrope_neox(
            &mut out,
            1,
            64,
            64,
            [3, 5, 9],
            [11, 11, 10],
            10_000.0,
            None,
            false,
        );
        let mut ref_t = orig.clone();
        let mut ref_h = orig.clone();
        let mut ref_w = orig;
        apply_rope(&mut ref_t, 1, 64, 64, 3.0, 10_000.0, None, true);
        apply_rope(&mut ref_h, 1, 64, 64, 5.0, 10_000.0, None, true);
        apply_rope(&mut ref_w, 1, 64, 64, 9.0, 10_000.0, None, true);
        assert_eq!(&out[0..11], &ref_t[0..11]);
        assert_eq!(&out[11..22], &ref_h[11..22]);
        assert_eq!(&out[22..32], &ref_w[22..32]);
        assert_eq!(&out[32..43], &ref_t[32..43]);
        assert_eq!(&out[43..54], &ref_h[43..54]);
        assert_eq!(&out[54..64], &ref_w[54..64]);
    }
}

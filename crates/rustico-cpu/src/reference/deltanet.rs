//! Gated DeltaNet (linear attention) layer of `qwen4exp`, one token at a time.
//!
//! Port of `build_layer_attn_linear` (llama.cpp `src/models/qwen4exp.cpp`), `ggml_ssm_conv` and
//! the CPU `gated_delta_net` op (`ggml/src/ggml-cpu/ops.cpp`), llama.cpp MIT, commit 5c28615b8.
//! Per token:
//! 1. `qkvz = W_qkvz·x` (q, k, v for the convolution; z gates the output), `ba = W_ba·x`;
//! 2. `beta = σ(b)`, `g = softplus(a + dt_bias) · A` (A = −exp(A_log), stored as `ssm_a`);
//! 3. causal depthwise convolution (kernel 4) over q|k|v with the last 3 inputs as state, SiLU;
//! 4. L2 norm of every q and k head;
//! 5. for each V head h (K head `h % n_k_heads`), with state `S` (`S_v × S_v`):
//!    `S ← exp(g)·S`; `δ = β·(v − Sᵀk)`; `S ← S + k δᵀ`; `o = Sᵀq / √S_v`;
//! 6. per-head RMSNorm of `o` times σ(z), then `W_out`.
//!
//! The state matrix is stored like ggml (`m[j·S_v + i] = S[i][j]`) so it can be compared and,
//! later, exchanged with the optimized kernels as is.

use super::{Matrix, WeightError, rms_norm, sigmoid, silu};

/// Shapes, all from `ModelConfig` (`ssm.*`).
#[derive(Clone, Copy, Debug)]
pub struct DeltaNetDims {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    /// Head size of q, k and v (`ssm.state_size`).
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl DeltaNetDims {
    pub fn qk_dim(&self) -> usize {
        self.n_k_heads * self.head_dim
    }
    pub fn v_dim(&self) -> usize {
        self.n_v_heads * self.head_dim
    }
    /// Channels of the convolution: q, k and v.
    pub fn conv_channels(&self) -> usize {
        2 * self.qk_dim() + self.v_dim()
    }
}

/// Recurrent state of one layer for one sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNetState {
    /// Last `conv_kernel − 1` convolution inputs per channel, oldest first.
    pub conv: Vec<f32>,
    /// `n_v_heads` matrices `head_dim × head_dim`, ggml layout.
    pub ssm: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(d: &DeltaNetDims) -> Self {
        Self {
            conv: vec![0.0; d.conv_channels() * (d.conv_kernel - 1)],
            ssm: vec![0.0; d.n_v_heads * d.head_dim * d.head_dim],
        }
    }
}

pub struct DeltaNetWeights<'a> {
    /// `[n_embd] → [conv_channels + v_dim]`: q | k | v | z.
    pub qkvz: Matrix<'a>,
    /// `[n_embd] → [2·n_v_heads]`: beta logits | alpha.
    pub beta_alpha: Matrix<'a>,
    /// `conv_channels × conv_kernel`, oldest tap first.
    pub conv1d: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// −exp(A_log) per V head.
    pub a: Vec<f32>,
    /// RMSNorm weight of the output, `head_dim`.
    pub norm: Vec<f32>,
    /// `[v_dim] → [n_embd]`.
    pub out: Matrix<'a>,
}

impl<'a> DeltaNetWeights<'a> {
    /// Weights of layer `il` (`blk.{il}.attn_qkv_gate`, `ssm_*`).
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        il: usize,
        d: &DeltaNetDims,
    ) -> Result<Self, WeightError> {
        let t = |n: &str| Matrix::from_model(m, &format!("blk.{il}.{n}"));
        let v = |n: &str| t(n)?.to_f32();
        let w = Self {
            qkvz: t("attn_qkv_gate.weight")?,
            beta_alpha: t("ssm_beta_alpha.weight")?,
            conv1d: v("ssm_conv1d.weight")?,
            dt_bias: v("ssm_dt.bias")?,
            a: v("ssm_a")?,
            norm: v("ssm_norm.weight")?,
            out: t("ssm_out.weight")?,
        };
        let shape = |name: &str, ok: bool| {
            if ok {
                Ok(())
            } else {
                Err(WeightError::Shape {
                    name: format!("blk.{il}.{name}"),
                    msg: format!("does not match {d:?}"),
                })
            }
        };
        shape(
            "attn_qkv_gate",
            w.qkvz.rows == d.conv_channels() + d.v_dim(),
        )?;
        shape("ssm_beta_alpha", w.beta_alpha.rows == 2 * d.n_v_heads)?;
        shape(
            "ssm_conv1d",
            w.conv1d.len() == d.conv_channels() * d.conv_kernel,
        )?;
        shape(
            "ssm_dt",
            w.dt_bias.len() == d.n_v_heads && w.a.len() == d.n_v_heads,
        )?;
        shape("ssm_norm", w.norm.len() == d.head_dim)?;
        shape("ssm_out", w.out.cols == d.v_dim())?;
        Ok(w)
    }
}

/// `ggml_softplus`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// L2 norm as llama.cpp builds it: `rms_norm(x, eps/n) / √n`.
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let tmp = x.to_vec();
    rms_norm(&tmp, None, eps / n, x);
    let s = 1.0 / n.sqrt();
    for v in x {
        *v *= s;
    }
}

/// Gate and step size per V head from the `beta_alpha` projection: returns (g, beta).
pub fn gate_beta(ba: &[f32], w: &DeltaNetWeights, n_v: usize) -> (Vec<f32>, Vec<f32>) {
    let beta = ba[..n_v].iter().map(|&b| sigmoid(b)).collect();
    let g = (0..n_v)
        .map(|h| softplus(ba[n_v + h] + w.dt_bias[h]) * w.a[h])
        .collect();
    (g, beta)
}

/// One step of the causal convolution (before SiLU); updates `conv_state`.
pub fn conv_step(
    qkv: &[f32],
    conv1d: &[f32],
    kernel: usize,
    conv_state: &mut [f32],
    out: &mut [f32],
) {
    let k1 = kernel - 1;
    for (c, o) in out.iter_mut().enumerate() {
        let st = &mut conv_state[c * k1..(c + 1) * k1];
        let w = &conv1d[c * kernel..(c + 1) * kernel];
        let mut sum = 0.0f32;
        for i in 0..k1 {
            sum += st[i] * w[i];
        }
        sum += qkv[c] * w[k1];
        *o = sum;
        st.copy_within(1.., 0);
        st[k1 - 1] = qkv[c];
    }
}

/// Per-token inputs of the delta rule (q, k already L2-normalized).
pub struct DeltaInputs<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    /// Log decay per V head.
    pub g: &'a [f32],
    pub beta: &'a [f32],
}

/// The delta-rule update and readout for all V heads. `out` is `n_v_heads × head_dim`.
pub fn delta_step(d: &DeltaNetDims, inp: &DeltaInputs, ssm: &mut [f32], out: &mut [f32]) {
    let DeltaInputs { q, k, v, g, beta } = *inp;
    let n = d.head_dim;
    let scale = 1.0 / (n as f32).sqrt();
    let mut delta = vec![0.0f32; n];
    for h in 0..d.n_v_heads {
        let kh = h % d.n_k_heads;
        let (qh, khv) = (&q[kh * n..(kh + 1) * n], &k[kh * n..(kh + 1) * n]);
        let vh = &v[h * n..(h + 1) * n];
        let m = &mut ssm[h * n * n..(h + 1) * n * n];
        let decay = g[h].exp();
        for x in m.iter_mut() {
            *x *= decay;
        }
        for j in 0..n {
            let row = &m[j * n..(j + 1) * n];
            let sum: f32 = row.iter().zip(khv).map(|(a, b)| a * b).sum();
            delta[j] = (vh[j] - sum) * beta[h];
        }
        for j in 0..n {
            for (x, &kk) in m[j * n..(j + 1) * n].iter_mut().zip(khv) {
                *x += kk * delta[j];
            }
        }
        for j in 0..n {
            let row = &m[j * n..(j + 1) * n];
            let sum: f32 = row.iter().zip(qh).map(|(a, b)| a * b).sum();
            out[h * n + j] = sum * scale;
        }
    }
}

/// Per-head RMSNorm of the delta output times σ(z) (`build_norm_gated`).
pub fn norm_gated(o: &[f32], z: &[f32], norm: &[f32], head_dim: usize, eps: f32, y: &mut [f32]) {
    for ((oh, zh), yh) in o
        .chunks(head_dim)
        .zip(z.chunks(head_dim))
        .zip(y.chunks_mut(head_dim))
    {
        rms_norm(oh, Some(norm), eps, yh);
        for (y, &z) in yh.iter_mut().zip(zh) {
            *y *= sigmoid(z);
        }
    }
}

/// Whole layer for one token: `x` (`n_embd`) → `y` (`n_embd`), updating `state`.
pub fn forward_token(
    d: &DeltaNetDims,
    w: &DeltaNetWeights,
    x: &[f32],
    state: &mut DeltaNetState,
    y: &mut [f32],
) -> Result<(), WeightError> {
    let ch = d.conv_channels();
    let mut qkvz = vec![0.0; w.qkvz.rows];
    w.qkvz.matvec(x, &mut qkvz)?;
    let mut ba = vec![0.0; w.beta_alpha.rows];
    w.beta_alpha.matvec(x, &mut ba)?;
    let (g, beta) = gate_beta(&ba, w, d.n_v_heads);

    let mut conv = vec![0.0; ch];
    conv_step(
        &qkvz[..ch],
        &w.conv1d,
        d.conv_kernel,
        &mut state.conv,
        &mut conv,
    );
    for c in &mut conv {
        *c = silu(*c);
    }
    let (qk, v) = conv.split_at_mut(2 * d.qk_dim());
    let (q, k) = qk.split_at_mut(d.qk_dim());
    for h in q.chunks_mut(d.head_dim).chain(k.chunks_mut(d.head_dim)) {
        l2_norm(h, d.eps);
    }
    let mut o = vec![0.0; d.v_dim()];
    let inp = DeltaInputs {
        q,
        k,
        v,
        g: &g,
        beta: &beta,
    };
    delta_step(d, &inp, &mut state.ssm, &mut o);
    let mut gated = vec![0.0; d.v_dim()];
    norm_gated(&o, &qkvz[ch..], &w.norm, d.head_dim, d.eps, &mut gated);
    w.out.matvec(&gated, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> DeltaNetDims {
        DeltaNetDims {
            n_k_heads: 1,
            n_v_heads: 2,
            head_dim: 2,
            conv_kernel: 3,
            eps: 1e-6,
        }
    }

    #[test]
    fn conv_is_causal_with_state() {
        let w = [1.0, 2.0, 3.0]; // one channel: oldest, previous, current
        let mut st = vec![0.0; 2];
        let mut o = [0.0];
        for (x, want) in [(1.0, 3.0), (10.0, 32.0), (100.0, 321.0), (0.0, 210.0)] {
            conv_step(&[x], &w, 3, &mut st, &mut o);
            assert_eq!(o[0], want);
        }
        assert_eq!(st, [100.0, 0.0]);
    }

    fn inp<'a>(k: &'a [f32], v: &'a [f32], g: &'a [f32], beta: &'a [f32]) -> DeltaInputs<'a> {
        DeltaInputs {
            q: k,
            k,
            v,
            g,
            beta,
        }
    }

    #[test]
    fn delta_rule_stores_and_recalls() {
        // beta = 1, no decay: after writing v under unit key k, reading with q = k returns v/√n.
        let d = dims();
        let mut ssm = vec![0.0; 8];
        let k = [1.0, 0.0];
        let v = [3.0, -2.0, 5.0, 7.0];
        let mut out = [0.0; 4];
        delta_step(
            &d,
            &inp(&k, &v, &[0.0, 0.0], &[1.0, 1.0]),
            &mut ssm,
            &mut out,
        );
        let s = 1.0 / 2f32.sqrt();
        assert_eq!(out, [3.0 * s, -2.0 * s, 5.0 * s, 7.0 * s]);
        // Writing the same key again with beta = 1 replaces (delta rule), it does not accumulate.
        delta_step(
            &d,
            &inp(&k, &v, &[0.0, 0.0], &[1.0, 1.0]),
            &mut ssm,
            &mut out,
        );
        assert_eq!(out, [3.0 * s, -2.0 * s, 5.0 * s, 7.0 * s]);
        // Decay g = ln(0.5) halves the memory before the update; beta = 0 means no write.
        let half = 0.5f32.ln();
        delta_step(
            &d,
            &inp(&k, &v, &[half, half], &[0.0, 0.0]),
            &mut ssm,
            &mut out,
        );
        assert!((out[0] - 1.5 * s).abs() < 1e-6);
    }

    #[test]
    fn l2_norm_unit_length() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_matches_definition() {
        assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-7);
        assert_eq!(softplus(30.0), 30.0);
    }
}

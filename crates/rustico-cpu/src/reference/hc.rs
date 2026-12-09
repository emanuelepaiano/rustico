//! Hyper-connections of `qwen4exp`: the residual is `count` parallel streams of `n_embd`
//! (`[stream][n_embd]` per token) instead of one vector with a pre-norm.
//!
//! Port of `build_hc_mix` / `build_hc_combine` and the `hc_init` repeat (llama.cpp
//! `src/models/qwen4exp.cpp`, MIT, commit 5c28615b8), unfused path as the CPU backend runs it.
//! - [`init`]: every stream starts as a copy of the token embedding.
//! - [`mix`] (before each block, and as the final norm): RMSNorm of each stream with its own slice
//!   of the `[count × n_embd]` weight; `[lo | inject] = W_down · xn / count`; `gate = W_up · silu(lo)`;
//!   block input = mean over streams of `xn ⊙ σ(gate)`. The final mixer has no inject rows.
//! - [`combine`] (after each block): stream `s` += `2σ(inject[s]) · block_out`.

use super::{Matrix, WeightError, rms_norm, sigmoid, silu};

#[derive(Clone, Copy, Debug)]
pub struct HcDims {
    pub n_embd: usize,
    /// Number of streams.
    pub count: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcDims {
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }
}

/// One mixer: `blk.{il}.hc_attn_*`, `blk.{il}.hc_ffn_*` or the final `output_hc_*`.
pub struct HcMixWeights<'a> {
    pub norm: Vec<f32>,
    /// `low_rank` rows, then `count` inject rows when the mixer has them.
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
}

impl<'a> HcMixWeights<'a> {
    /// `prefix` is e.g. `blk.0.hc_attn` (down rows fused with inject: `_down_inject`) or
    /// `output_hc` (plain `_down`).
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        prefix: &str,
        d: &HcDims,
    ) -> Result<Self, WeightError> {
        let down = Matrix::from_model(m, &format!("{prefix}_down_inject.weight"))
            .or_else(|_| Matrix::from_model(m, &format!("{prefix}_down.weight")))?;
        let w = Self {
            norm: Matrix::from_model(m, &format!("{prefix}_norm.weight"))?.to_f32()?,
            down,
            up: Matrix::from_model(m, &format!("{prefix}_up.weight"))?,
        };
        let ok = w.norm.len() == d.width()
            && w.down.cols == d.width()
            && (w.down.rows == d.low_rank || w.down.rows == d.low_rank + d.count)
            && w.up.cols == d.low_rank
            && w.up.rows == d.width();
        if !ok {
            return Err(WeightError::Shape {
                name: format!("{prefix}_*"),
                msg: format!("does not match {d:?}"),
            });
        }
        Ok(w)
    }

    pub fn has_inject(&self, d: &HcDims) -> bool {
        self.down.rows == d.low_rank + d.count
    }
}

/// The initial residual: `count` copies of the embedding `x`.
pub fn init(d: &HcDims, x: &[f32]) -> Vec<f32> {
    x.repeat(d.count)
}

/// Per-stream RMSNorm of `res` (`count × n_embd`), each stream with its own weight slice.
pub fn norm_streams(d: &HcDims, norm: &[f32], res: &[f32], xn: &mut [f32]) {
    let n = d.n_embd;
    for s in 0..d.count {
        let r = s * n..(s + 1) * n;
        rms_norm(&res[r.clone()], Some(&norm[r.clone()]), d.eps, &mut xn[r]);
    }
}

/// Mean over the streams of `xn ⊙ σ(gate)` (ggml adds the streams in order, then scales).
pub fn gated_mean(d: &HcDims, xn: &[f32], gate: &[f32], y: &mut [f32]) {
    let n = d.n_embd;
    y.fill(0.0);
    for s in 0..d.count {
        let r = s * n..(s + 1) * n;
        for ((o, &x), &g) in y.iter_mut().zip(&xn[r.clone()]).zip(&gate[r]) {
            let v = x * sigmoid(g);
            *o = if s == 0 { v } else { *o + v };
        }
    }
    let inv = 1.0 / d.count as f32;
    for o in y.iter_mut() {
        *o *= inv;
    }
}

/// Mixes the residual `res` (`count × n_embd`) into the block input `y` (`n_embd`).
/// Returns the scatter logits (`count`) when the mixer has inject rows.
pub fn mix(
    d: &HcDims,
    w: &HcMixWeights,
    res: &[f32],
    y: &mut [f32],
) -> Result<Option<Vec<f32>>, WeightError> {
    let mut xn = vec![0.0; d.width()];
    norm_streams(d, &w.norm, res, &mut xn);
    let mut lo = vec![0.0; w.down.rows];
    w.down.matvec(&xn, &mut lo)?;
    let inv = 1.0 / d.count as f32;
    for v in &mut lo {
        *v *= inv;
    }
    let inject = w.has_inject(d).then(|| lo[d.low_rank..].to_vec());
    lo.truncate(d.low_rank);
    for v in &mut lo {
        *v = silu(*v);
    }
    let mut gate = vec![0.0; d.width()];
    w.up.matvec(&lo, &mut gate)?;
    gated_mean(d, &xn, &gate, y);
    Ok(inject)
}

/// Adds the block output `out` (`n_embd`) to each stream of `res`, scaled by `2σ(inject[s])`.
pub fn combine(d: &HcDims, res: &mut [f32], out: &[f32], inject: &[f32]) {
    for (s, stream) in res.chunks_mut(d.n_embd).enumerate() {
        let w = 2.0 * sigmoid(inject[s]);
        for (r, &o) in stream.iter_mut().zip(out) {
            *r += o * w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_repeats_and_combine_scales() {
        let d = HcDims {
            n_embd: 2,
            count: 3,
            low_rank: 1,
            eps: 1e-6,
        };
        let mut res = init(&d, &[1.0, 2.0]);
        assert_eq!(res, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        // inject 0 → weight 1 (plain residual add); large ± → about 2 and 0.
        combine(&d, &mut res, &[10.0, 20.0], &[0.0, 40.0, -40.0]);
        assert_eq!(res, [11.0, 22.0, 21.0, 42.0, 1.0, 2.0]);
    }

    #[test]
    fn mix_with_zero_projections_is_half_the_normed_mean() {
        use rustico_gguf::GgmlType;
        let d = HcDims {
            n_embd: 2,
            count: 2,
            low_rank: 1,
            eps: 0.0,
        };
        let zeros = vec![0u8; 4 * 3 * 4];
        let w = HcMixWeights {
            norm: vec![1.0, 1.0, 2.0, 2.0],
            down: Matrix::new(GgmlType::F32, 4, 3, &zeros).unwrap(),
            up: Matrix::new(GgmlType::F32, 1, 4, &zeros[..16]).unwrap(),
        };
        let mut y = [0.0; 2];
        // stream 0 = [3, 4] (rms √12.5), stream 1 = [1, 1] (rms 1, weight 2)
        let inject = mix(&d, &w, &[3.0, 4.0, 1.0, 1.0], &mut y).unwrap();
        assert_eq!(inject, Some(vec![0.0, 0.0]));
        // silu(0) = 0 → gate 0 → σ = 1/2; mean of the two normed streams, halved.
        let r = 12.5f32.sqrt();
        let want = [(3.0 / r + 2.0) / 4.0, (4.0 / r + 2.0) / 4.0];
        assert!(
            (y[0] - want[0]).abs() < 1e-6 && (y[1] - want[1]).abs() < 1e-6,
            "{y:?}"
        );
    }
}

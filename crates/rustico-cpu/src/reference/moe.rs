//! Mixture-of-experts FFN of `qwen4exp`, one token at a time.
//!
//! Port of `build_layer_ffn` (llama.cpp `src/models/qwen4exp.cpp`) and of the softmax-gated path
//! of `llm_graph_context::build_moe_ffn` (`src/llama-graph.cpp`), MIT, commit 5c28615b8:
//! 1. Router: `p = softmax(W_r · x)` over `n_expert` experts; the `n_used` most probable are
//!    kept, in decreasing order (ties: lower index first; ggml's argsort leaves them unspecified).
//! 2. Weights: their probabilities divided by their sum (clamped to ≥ 2⁻¹⁴, the smallest normal
//!    f16, as ggml does when the model sets no epsilon). No extra scale for this model.
//! 3. Each kept expert is a SwiGLU FFN; outputs are weighted and added in rank order.
//! 4. Shared expert: a SwiGLU FFN scaled by `σ(w_s · x)`, added to the routed sum.

use super::{Matrix, WeightError, sigmoid, swiglu_ffn};

#[derive(Clone, Copy, Debug)]
pub struct MoeDims {
    pub n_expert: usize,
    pub n_used: usize,
}

/// Smallest normal f16: ggml's floor for the weight sum.
const WEIGHT_SUM_MIN: f32 = 1.0 / 16384.0;

pub struct SharedExpert<'a> {
    pub up: Matrix<'a>,
    pub gate: Matrix<'a>,
    pub down: Matrix<'a>,
    /// One row: the scalar gate logit.
    pub gate_inp: Matrix<'a>,
}

pub struct MoeWeights<'a> {
    /// `[n_embd] → [n_expert]`.
    pub router: Matrix<'a>,
    pub up: Vec<Matrix<'a>>,
    pub gate: Vec<Matrix<'a>>,
    pub down: Vec<Matrix<'a>>,
    pub shared: Option<SharedExpert<'a>>,
}

impl<'a> MoeWeights<'a> {
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        il: usize,
        d: &MoeDims,
    ) -> Result<Self, WeightError> {
        let name = |n: &str| format!("blk.{il}.{n}.weight");
        let t = |n: &str| Matrix::from_model(m, &name(n));
        let stack = |n: &str| Matrix::stack_from_model(m, &name(n));
        let shared = match t("ffn_up_shexp") {
            Ok(up) => Some(SharedExpert {
                up,
                gate: t("ffn_gate_shexp")?,
                down: t("ffn_down_shexp")?,
                gate_inp: t("ffn_gate_inp_shexp")?,
            }),
            Err(WeightError::Missing(_)) => None,
            Err(e) => return Err(e),
        };
        let w = Self {
            router: t("ffn_gate_inp")?,
            up: stack("ffn_up_exps")?,
            gate: stack("ffn_gate_exps")?,
            down: stack("ffn_down_exps")?,
            shared,
        };
        let n_embd = w.router.cols;
        let ok = w.router.rows == d.n_expert
            && [&w.up, &w.gate, &w.down]
                .iter()
                .all(|s| s.len() == d.n_expert)
            && w.up[0].cols == n_embd
            && w.gate[0].rows == w.up[0].rows
            && w.down[0].cols == w.up[0].rows
            && w.down[0].rows == n_embd
            && d.n_used <= d.n_expert
            && w.shared.as_ref().is_none_or(|s| {
                s.up.cols == n_embd && s.down.rows == n_embd && s.gate_inp.rows == 1
            });
        if !ok {
            return Err(WeightError::Shape {
                name: format!("blk.{il}.ffn_*"),
                msg: format!("does not match {d:?}"),
            });
        }
        Ok(w)
    }
}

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

/// The whole FFN for one token: `x` → `y` (`n_embd`).
pub fn forward(d: &MoeDims, w: &MoeWeights, x: &[f32], y: &mut [f32]) -> Result<(), WeightError> {
    let mut logits = vec![0.0; d.n_expert];
    w.router.matvec(x, &mut logits)?;
    let (experts, weights) = route(d, &softmax(&logits));
    let mut out = vec![0.0; y.len()];
    for (i, (&e, &wt)) in experts.iter().zip(&weights).enumerate() {
        swiglu_ffn(x, &w.up[e], &w.gate[e], &w.down[e], &mut out)?;
        for (o, &v) in y.iter_mut().zip(&out) {
            let v = v * wt;
            *o = if i == 0 { v } else { *o + v };
        }
    }
    if let Some(s) = &w.shared {
        swiglu_ffn(x, &s.up, &s.gate, &s.down, &mut out)?;
        let mut g = [0.0];
        s.gate_inp.matvec(x, &mut g)?;
        let g = sigmoid(g[0]);
        for (o, &v) in y.iter_mut().zip(&out) {
            *o += v * g;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[1.0, 2.0, 3.0, 1000.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[3] > 0.999);
    }

    #[test]
    fn route_keeps_top_and_normalizes() {
        let d = MoeDims {
            n_expert: 5,
            n_used: 2,
        };
        let (e, w) = route(&d, &[0.1, 0.4, 0.1, 0.2, 0.2]);
        // ties between 3 and 4: lower index first
        assert_eq!(e, [1, 3]);
        assert!((w[0] - 2.0 / 3.0).abs() < 1e-6 && (w[1] - 1.0 / 3.0).abs() < 1e-6);
        // a vanishing sum is clamped, not divided by zero
        let (_, w) = route(&d, &[0.0; 5]);
        assert_eq!(w, [0.0, 0.0]);
    }
}

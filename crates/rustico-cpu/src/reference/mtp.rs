//! Multi-token prediction (MTP, `nextn`) block of `qwen4exp`, one token at a time.
//!
//! Port of `llama_model_qwen4exp::graph_mtp` (llama.cpp `src/models/qwen4exp.cpp`, MIT, commit
//! 5c28615b8), driven as `common/speculative.cpp` drives it: at position `p` the block takes the
//! token `x_p` and the main model's hyper-connection residual `h_{p−1}` (`count × n_embd`, zeros
//! for the first token) and predicts `x_{p+1}`.
//! 1. `h_norm = RMSNorm(h)` over the whole `count × n_embd` vector; `e_norm = RMSNorm(embd(x_p))`.
//! 2. Stream `s` of the residual: `W_eh · [e_norm | h_norm_s]`.
//! 3. One layer on it: hyper-connection mix, sparse attention (own KV cache), combine, mix, MoE,
//!    combine. The resulting residual is `h` for the next draft step.
//! 4. Its own final mixer (`nextn.hc_head_*`), then the shared `output` projection.

use super::hc::{self, HcDims, HcMixWeights};
use super::moe::{self, MoeDims, MoeWeights};
use super::qsa::{self, QsaCache, QsaDims, QsaWeights};
use super::{Matrix, WeightError, rms_norm};

#[derive(Clone, Copy, Debug)]
pub struct MtpDims {
    pub hc: HcDims,
    pub attn: QsaDims,
    pub moe: MoeDims,
}

pub struct MtpWeights<'a> {
    pub tok_embd: Matrix<'a>,
    pub enorm: Vec<f32>,
    /// `count × n_embd`: one norm over the whole residual.
    pub hnorm: Vec<f32>,
    /// `[2 · n_embd] → [n_embd]`, applied per stream.
    pub eh_proj: Matrix<'a>,
    pub attn_mix: HcMixWeights<'a>,
    pub attn: QsaWeights<'a>,
    pub ffn_mix: HcMixWeights<'a>,
    pub ffn: MoeWeights<'a>,
    pub head_mix: HcMixWeights<'a>,
    pub output: Matrix<'a>,
}

impl<'a> MtpWeights<'a> {
    /// The MTP block stored as layer `il` (`n_layer`, after the main layers).
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        il: usize,
        d: &MtpDims,
    ) -> Result<Self, WeightError> {
        let t = |n: &str| Matrix::from_model(m, &format!("blk.{il}.nextn.{n}.weight"));
        let w = Self {
            tok_embd: Matrix::from_model(m, "token_embd.weight")?,
            enorm: t("enorm")?.to_f32()?,
            hnorm: t("hnorm")?.to_f32()?,
            eh_proj: t("eh_proj")?,
            attn_mix: HcMixWeights::from_model(m, &format!("blk.{il}.hc_attn"), &d.hc)?,
            attn: QsaWeights::from_model(m, il, &d.attn)?,
            ffn_mix: HcMixWeights::from_model(m, &format!("blk.{il}.hc_ffn"), &d.hc)?,
            ffn: MoeWeights::from_model(m, il, &d.moe)?,
            head_mix: HcMixWeights::from_model(m, &format!("blk.{il}.nextn.hc_head"), &d.hc)?,
            output: Matrix::from_model(m, "output.weight")?,
        };
        let n = d.hc.n_embd;
        let ok = w.tok_embd.cols == n
            && w.enorm.len() == n
            && w.hnorm.len() == d.hc.width()
            && w.eh_proj.cols == 2 * n
            && w.eh_proj.rows == n
            && w.output.cols == n
            && !w.head_mix.has_inject(&d.hc);
        if !ok {
            return Err(WeightError::Shape {
                name: format!("blk.{il}.nextn.*"),
                msg: format!("does not match {d:?}"),
            });
        }
        Ok(w)
    }
}

/// The block's own attention cache, one per sequence.
#[derive(Clone, Debug, Default)]
pub struct MtpState {
    pub cache: QsaCache,
}

/// Step 1–2: the block's initial residual (`count × n_embd`) from token `tok` and `h`.
pub fn input_residual(
    d: &MtpDims,
    w: &MtpWeights,
    tok: u32,
    h: &[f32],
    res: &mut [f32],
) -> Result<(), WeightError> {
    let n = d.hc.n_embd;
    let mut e = vec![0.0; n];
    w.tok_embd.row(tok as usize, &mut e)?;
    let mut eh = vec![0.0; 2 * n];
    rms_norm(&e, Some(&w.enorm), d.hc.eps, &mut eh[..n]);
    let mut hn = vec![0.0; d.hc.width()];
    rms_norm(h, Some(&w.hnorm), d.hc.eps, &mut hn);
    for (s, out) in res.chunks_mut(n).enumerate() {
        eh[n..].copy_from_slice(&hn[s * n..(s + 1) * n]);
        w.eh_proj.matvec(&eh, out)?;
    }
    Ok(())
}

/// One MTP step for `tok` at position `state.cache.len`: writes the next draft step's `h`
/// (`count × n_embd`) and the normalized output (`n_embd`, the input of [`logits`]).
pub fn forward_token(
    d: &MtpDims,
    w: &MtpWeights,
    tok: u32,
    h: &[f32],
    state: &mut MtpState,
    h_out: &mut [f32],
    norm_out: &mut [f32],
) -> Result<(), WeightError> {
    let n = d.hc.n_embd;
    input_residual(d, w, tok, h, h_out)?;
    let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);

    let inject = hc::mix(&d.hc, &w.attn_mix, h_out, &mut x)?.expect("attention mixer inject");
    qsa::forward_token(&d.attn, &w.attn, &x, &mut state.cache, &mut y)?;
    hc::combine(&d.hc, h_out, &y, &inject);

    let inject = hc::mix(&d.hc, &w.ffn_mix, h_out, &mut x)?.expect("FFN mixer inject");
    moe::forward(&d.moe, &w.ffn, &x, &mut y)?;
    hc::combine(&d.hc, h_out, &y, &inject);

    hc::mix(&d.hc, &w.head_mix, h_out, norm_out)?;
    Ok(())
}

/// Vocabulary logits from the normalized output.
pub fn logits(w: &MtpWeights, norm: &[f32], out: &mut [f32]) -> Result<(), WeightError> {
    w.output.matvec(norm, out)
}

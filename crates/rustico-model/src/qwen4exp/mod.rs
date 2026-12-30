//! `qwen4exp` (Qwen4-35B-A3B): block dimensions from [`ModelConfig`] and weight views by GGUF
//! tensor name, with their shapes checked (ADR-002). Names and layout follow llama.cpp's
//! `src/models/qwen4exp.cpp` (MIT, commit 5c28615b8).

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    MtpDims, MtpViews, QsaDims, QsaViews, Rope, SharedExpertViews,
};
use rustico_backend::{QTensor, ViewError};
use rustico_gguf::GgufModel;

use crate::{LayerKind, ModelConfig};

mod graph;
pub(crate) mod media;
pub use graph::{
    Checkpoint, GraphError, LOGIT_ROWS, Logits, MTP_BATCH, Model, MtpState, State, Workspace,
};
pub use media::{Media, rope_positions};

/// Block dimensions of the main layers, derived from the model's metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Dims {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub hc: HcDims,
    pub delta: DeltaNetDims,
    /// Sparse attention; `kpool` is replaced by the layer's own compress ratio.
    pub attn: QsaDims,
    pub moe: MoeDims,
    /// `(layer, params)`.
    pub engram: Option<(usize, EngramParams)>,
    pub layers: Vec<LayerKind>,
}

impl Dims {
    pub fn from_config(c: &ModelConfig) -> Self {
        let n_embd = c.n_embd as usize;
        let hc = HcDims {
            n_embd,
            count: c.hyper_conn.count as usize,
            low_rank: c.hyper_conn.low_rank as usize,
            eps: c.rms_eps,
        };
        let engram = c.engram.as_ref().map(|e| {
            (
                e.layer as usize,
                EngramParams {
                    n_embd,
                    count: hc.count,
                    eps: c.rms_eps,
                    ngram_size: e.ngram_size as usize,
                    heads_per_ngram: e.heads_per_ngram as usize,
                    head_dim: e.head_dim as usize,
                    conv_kernel: e.conv_kernel as usize,
                    eos: e.eos_token_id,
                    multipliers: e.layer_multipliers.clone(),
                    offsets: e.head_offsets.clone(),
                    vocab_sizes: e.head_vocab_sizes.clone(),
                },
            )
        });
        Self {
            n_embd,
            n_vocab: c.n_vocab as usize,
            hc,
            delta: DeltaNetDims {
                n_k_heads: c.ssm.group_count as usize,
                n_v_heads: c.ssm.time_step_rank as usize,
                head_dim: c.ssm.state_size as usize,
                conv_kernel: c.ssm.conv_kernel as usize,
                eps: c.rms_eps,
            },
            attn: QsaDims {
                n_head: c.n_head as usize,
                n_head_kv: c.n_head_kv as usize,
                head_dim: c.head_dim_k as usize,
                eps: c.rms_eps,
                rope: Rope {
                    n_dims: c.rope.n_dims as usize,
                    freq_base: c.rope.freq_base,
                    sections: c.rope.sections,
                    interleaved: true,
                },
                idx_n_head: c.indexer.n_head as usize,
                idx_head_dim: c.indexer.head_dim as usize,
                kpool: c.indexer.kpool as usize,
                top_k: c.indexer.top_k as usize,
            },
            moe: MoeDims {
                n_expert: c.moe.n_expert as usize,
                n_used: c.moe.n_expert_used as usize,
            },
            engram,
            layers: c.layers[..c.n_layer() as usize].to_vec(),
        }
    }

    /// Sparse-attention dimensions of a layer with this compress ratio.
    pub fn attn_with(&self, compress_ratio: u32) -> QsaDims {
        QsaDims {
            kpool: compress_ratio as usize,
            ..self.attn
        }
    }

    /// Dimensions of the MTP block (its attention uses the indexer's default compress ratio).
    pub fn mtp(&self) -> MtpDims {
        MtpDims {
            hc: self.hc,
            attn: self.attn,
            moe: self.moe,
        }
    }
}

/// Token mixer of a main layer.
#[derive(Clone, Debug)]
pub enum MixerViews<'m> {
    Recurrent(Box<DeltaNetViews<'m>>),
    Sparse(QsaDims, Box<QsaViews<'m>>),
}

#[derive(Clone, Debug)]
pub struct LayerViews<'m> {
    pub attn_mix: HcMixViews<'m>,
    pub mixer: MixerViews<'m>,
    pub ffn_mix: HcMixViews<'m>,
    pub ffn: MoeViews<'m>,
}

/// Every weight of the main model (the MTP block apart: [`load_mtp`]).
#[derive(Clone, Debug)]
pub struct ModelViews<'m> {
    pub dims: Dims,
    pub tok_embd: QTensor<'m>,
    pub layers: Vec<LayerViews<'m>>,
    pub engram: Option<EngramViews<'m>>,
    /// Final mixer (no inject rows): the output norm.
    pub head_mix: HcMixViews<'m>,
    pub output: QTensor<'m>,
}

fn t<'m>(m: &'m GgufModel, name: &str) -> Result<QTensor<'m>, ViewError> {
    QTensor::from_model(m, name)
}

fn check(ok: bool, name: impl Into<String>, what: impl std::fmt::Debug) -> Result<(), ViewError> {
    if ok {
        Ok(())
    } else {
        Err(ViewError::Shape {
            name: name.into(),
            msg: format!("does not match {what:?}"),
        })
    }
}

pub fn load<'m>(m: &'m GgufModel, c: &ModelConfig) -> Result<ModelViews<'m>, ViewError> {
    let dims = Dims::from_config(c);
    let mut layers = Vec::with_capacity(dims.layers.len());
    for (il, kind) in dims.layers.iter().enumerate() {
        let mixer = match *kind {
            LayerKind::Recurrent => {
                MixerViews::Recurrent(Box::new(load_deltanet(m, il, &dims.delta)?))
            }
            LayerKind::SparseAttention { compress_ratio } => {
                let d = dims.attn_with(compress_ratio);
                MixerViews::Sparse(d, Box::new(load_qsa(m, il, &d)?))
            }
        };
        let mix = |p: &str| load_hc_mix(m, &format!("blk.{il}.{p}"), &dims.hc, true);
        layers.push(LayerViews {
            attn_mix: mix("hc_attn")?,
            mixer,
            ffn_mix: mix("hc_ffn")?,
            ffn: load_moe(m, il, &dims.moe, dims.n_embd)?,
        });
    }
    let engram = match &dims.engram {
        Some((il, p)) => Some(load_engram(m, *il, p)?),
        None => None,
    };
    let v = ModelViews {
        tok_embd: t(m, "token_embd.weight")?,
        layers,
        engram,
        head_mix: load_hc_mix(m, "output_hc", &dims.hc, false)?,
        output: t(m, "output.weight")?,
        dims,
    };
    let d = &v.dims;
    check(
        v.tok_embd.has_shape(d.n_embd, d.n_vocab, 1) && v.output.has_shape(d.n_embd, d.n_vocab, 1),
        "token_embd/output",
        (d.n_embd, d.n_vocab),
    )?;
    Ok(v)
}

/// The mixer `{prefix}_*`; layer mixers have `count` inject rows in the down projection.
pub fn load_hc_mix<'m>(
    m: &'m GgufModel,
    prefix: &str,
    d: &HcDims,
    inject: bool,
) -> Result<HcMixViews<'m>, ViewError> {
    let down = t(m, &format!("{prefix}_down_inject.weight"))
        .or_else(|_| t(m, &format!("{prefix}_down.weight")))?;
    let w = HcMixViews {
        norm: t(m, &format!("{prefix}_norm.weight"))?,
        down,
        up: t(m, &format!("{prefix}_up.weight"))?,
    };
    let low = d.low_rank + if inject { d.count } else { 0 };
    check(
        w.norm.len() == d.width()
            && w.down.has_shape(d.width(), low, 1)
            && w.up.has_shape(d.low_rank, d.width(), 1),
        format!("{prefix}_*"),
        d,
    )?;
    Ok(w)
}

pub fn load_deltanet<'m>(
    m: &'m GgufModel,
    il: usize,
    d: &DeltaNetDims,
) -> Result<DeltaNetViews<'m>, ViewError> {
    let n = |s: &str| format!("blk.{il}.{s}");
    let w = DeltaNetViews {
        qkvz: t(m, &n("attn_qkv_gate.weight"))?,
        beta_alpha: t(m, &n("ssm_beta_alpha.weight"))?,
        conv1d: t(m, &n("ssm_conv1d.weight"))?,
        dt_bias: t(m, &n("ssm_dt.bias"))?,
        a: t(m, &n("ssm_a"))?,
        norm: t(m, &n("ssm_norm.weight"))?,
        out: t(m, &n("ssm_out.weight"))?,
    };
    check(
        w.qkvz.rows == d.conv_channels() + d.v_dim()
            && w.beta_alpha.rows == 2 * d.n_v_heads
            && w.conv1d.len() == d.conv_channels() * d.conv_kernel
            && w.dt_bias.len() == d.n_v_heads
            && w.a.len() == d.n_v_heads
            && w.norm.len() == d.head_dim
            && w.out.cols == d.v_dim(),
        n("attn_qkv_gate/ssm_*"),
        d,
    )?;
    Ok(w)
}

pub fn load_qsa<'m>(m: &'m GgufModel, il: usize, d: &QsaDims) -> Result<QsaViews<'m>, ViewError> {
    let n = |s: &str| format!("blk.{il}.{s}.weight");
    let w = QsaViews {
        q: t(m, &n("attn_q"))?,
        k: t(m, &n("attn_k"))?,
        v: t(m, &n("attn_v"))?,
        q_norm: t(m, &n("attn_q_norm"))?,
        k_norm: t(m, &n("attn_k_norm"))?,
        o: t(m, &n("attn_output"))?,
        idx_q: t(m, &n("indexer.q_proj"))?,
        idx_k: t(m, &n("indexer.k_proj"))?,
        idx_q_norm: t(m, &n("indexer.q_norm"))?,
        idx_k_norm: t(m, &n("indexer.k_norm"))?,
    };
    check(
        w.q.rows == 2 * d.q_dim()
            && w.k.rows == d.kv_dim()
            && w.v.rows == d.kv_dim()
            && w.q_norm.len() == d.head_dim
            && w.k_norm.len() == d.head_dim
            && w.o.cols == d.q_dim()
            && w.idx_q.rows == d.idx_n_head * d.idx_head_dim
            && w.idx_k.rows == d.idx_head_dim
            && w.idx_q_norm.len() == d.idx_head_dim
            && w.idx_k_norm.len() == d.idx_head_dim,
        format!("blk.{il}.attn_*/indexer.*"),
        d,
    )?;
    Ok(w)
}

pub fn load_moe<'m>(
    m: &'m GgufModel,
    il: usize,
    d: &MoeDims,
    n_embd: usize,
) -> Result<MoeViews<'m>, ViewError> {
    let n = |s: &str| format!("blk.{il}.{s}.weight");
    let shared = match t(m, &n("ffn_up_shexp")) {
        Ok(up) => Some(SharedExpertViews {
            up,
            gate: t(m, &n("ffn_gate_shexp"))?,
            down: t(m, &n("ffn_down_shexp"))?,
            gate_inp: t(m, &n("ffn_gate_inp_shexp"))?,
        }),
        Err(ViewError::Missing(_)) => None,
        Err(e) => return Err(e),
    };
    let w = MoeViews {
        router: t(m, &n("ffn_gate_inp"))?,
        up: t(m, &n("ffn_up_exps"))?,
        gate: t(m, &n("ffn_gate_exps"))?,
        down: t(m, &n("ffn_down_exps"))?,
        shared,
    };
    let ff = w.up.rows;
    check(
        w.router.has_shape(n_embd, d.n_expert, 1)
            && w.up.has_shape(n_embd, ff, d.n_expert)
            && w.gate.has_shape(n_embd, ff, d.n_expert)
            && w.down.has_shape(ff, n_embd, d.n_expert)
            && d.n_used <= d.n_expert
            && w.shared.as_ref().is_none_or(|s| {
                s.up.cols == n_embd
                    && s.gate.has_shape(n_embd, s.up.rows, 1)
                    && s.down.has_shape(s.up.rows, n_embd, 1)
                    && s.gate_inp.has_shape(n_embd, 1, 1)
            }),
        format!("blk.{il}.ffn_*"),
        d,
    )?;
    Ok(w)
}

pub fn load_engram<'m>(
    m: &'m GgufModel,
    il: usize,
    p: &EngramParams,
) -> Result<EngramViews<'m>, ViewError> {
    let n = |s: &str| format!("blk.{il}.ple_{s}.weight");
    let w = EngramViews {
        table: t(m, "per_layer_token_embd.weight")?,
        key: t(m, &n("key"))?,
        value: t(m, &n("value"))?,
        norm_key: t(m, &n("norm_key"))?,
        norm_query: t(m, &n("norm_query"))?,
        norm_conv: t(m, &n("norm_conv"))?,
        conv1d: t(m, &n("conv1d"))?,
    };
    let emb = p.n_heads() * p.head_dim;
    let rows_needed = (0..p.n_heads())
        .map(|h| p.offsets[h] as usize + p.vocab_sizes[h] as usize)
        .max()
        .unwrap_or(0);
    check(
        w.table.cols == p.head_dim
            && w.table.rows >= rows_needed
            && w.key.has_shape(emb, p.width(), 1)
            && w.value.has_shape(emb, p.n_embd, 1)
            && [&w.norm_key, &w.norm_query, &w.norm_conv]
                .iter()
                .all(|v| v.len() == p.width())
            && w.conv1d.len() == p.width() * p.conv_kernel,
        format!("blk.{il}.ple_*"),
        p,
    )?;
    Ok(w)
}

/// The MTP block `blk.{il}` (`il` = `n_layer`).
pub fn load_mtp<'m>(m: &'m GgufModel, il: usize, d: &MtpDims) -> Result<MtpViews<'m>, ViewError> {
    let n = |s: &str| format!("blk.{il}.nextn.{s}.weight");
    let n_embd = d.hc.n_embd;
    let w = MtpViews {
        tok_embd: t(m, "token_embd.weight")?,
        enorm: t(m, &n("enorm"))?,
        hnorm: t(m, &n("hnorm"))?,
        eh_proj: t(m, &n("eh_proj"))?,
        attn_mix: load_hc_mix(m, &format!("blk.{il}.hc_attn"), &d.hc, true)?,
        attn: load_qsa(m, il, &d.attn)?,
        ffn_mix: load_hc_mix(m, &format!("blk.{il}.hc_ffn"), &d.hc, true)?,
        ffn: load_moe(m, il, &d.moe, n_embd)?,
        head_mix: load_hc_mix(m, &format!("blk.{il}.nextn.hc_head"), &d.hc, false)?,
        output: t(m, "output.weight")?,
    };
    check(
        w.tok_embd.cols == n_embd
            && w.enorm.len() == n_embd
            && w.hnorm.len() == d.hc.width()
            && w.eh_proj.has_shape(2 * n_embd, n_embd, 1)
            && w.output.cols == n_embd,
        format!("blk.{il}.nextn.*"),
        d,
    )?;
    Ok(w)
}

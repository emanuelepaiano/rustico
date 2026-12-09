//! The whole `qwen4exp` model as the composition of the reference blocks, one token at a time.
//!
//! Port of the main graph of `llama_model_qwen4exp::graph` (llama.cpp `src/models/qwen4exp.cpp`,
//! MIT, commit 5c28615b8). Everything comes from [`ModelConfig`]:
//! - the residual starts as `count` copies of the token embedding;
//! - each main layer: Engram (on its layer), attention mixer, Gated DeltaNet or sparse attention
//!   (per [`LayerKind`]), combine, FFN mixer, MoE, combine;
//! - the final mixer is the output norm; `output` gives the logits.
//!
//! The MTP block after the main layers is in [`super::mtp`]; it reads the residual returned here.

use rustico_model::{LayerKind, ModelConfig};

use super::deltanet::{self, DeltaNetDims, DeltaNetState, DeltaNetWeights};
use super::engram::{self, EngramParams, EngramState, EngramWeights};
use super::hc::{self, HcDims, HcMixWeights};
use super::moe::{self, MoeDims, MoeWeights};
use super::qsa::{self, QsaCache, QsaDims, QsaWeights};
use super::{Matrix, Rope, WeightError};

/// Block dimensions of the main layers, derived from the model's metadata.
#[derive(Clone, Debug)]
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
}

pub enum Mixer<'a> {
    Recurrent(DeltaNetWeights<'a>),
    Sparse(QsaDims, Box<QsaWeights<'a>>),
}

pub struct Layer<'a> {
    pub attn_mix: HcMixWeights<'a>,
    pub mixer: Mixer<'a>,
    pub ffn_mix: HcMixWeights<'a>,
    pub ffn: MoeWeights<'a>,
}

pub struct Model<'a> {
    pub dims: Dims,
    pub tok_embd: Matrix<'a>,
    pub layers: Vec<Layer<'a>>,
    pub engram: Option<EngramWeights<'a>>,
    pub head_mix: HcMixWeights<'a>,
    pub output: Matrix<'a>,
}

/// Per-layer state of one sequence.
pub enum LayerState {
    Recurrent(DeltaNetState),
    Sparse(QsaCache),
}

pub struct State {
    pub layers: Vec<LayerState>,
    pub engram: Option<EngramState>,
    /// Tokens processed so far.
    pub pos: usize,
}

impl<'a> Model<'a> {
    pub fn from_model(
        m: &'a rustico_gguf::GgufModel,
        c: &ModelConfig,
    ) -> Result<Self, WeightError> {
        let dims = Dims::from_config(c);
        let mut layers = Vec::with_capacity(dims.layers.len());
        for (il, kind) in dims.layers.iter().enumerate() {
            let mixer = match *kind {
                LayerKind::Recurrent => {
                    Mixer::Recurrent(DeltaNetWeights::from_model(m, il, &dims.delta)?)
                }
                LayerKind::SparseAttention { compress_ratio } => {
                    let d = dims.attn_with(compress_ratio);
                    Mixer::Sparse(d, Box::new(QsaWeights::from_model(m, il, &d)?))
                }
            };
            layers.push(Layer {
                attn_mix: HcMixWeights::from_model(m, &format!("blk.{il}.hc_attn"), &dims.hc)?,
                mixer,
                ffn_mix: HcMixWeights::from_model(m, &format!("blk.{il}.hc_ffn"), &dims.hc)?,
                ffn: MoeWeights::from_model(m, il, &dims.moe)?,
            });
        }
        let engram = match &dims.engram {
            Some((il, p)) => Some(EngramWeights::from_model(m, *il, p)?),
            None => None,
        };
        let model = Self {
            tok_embd: Matrix::from_model(m, "token_embd.weight")?,
            layers,
            engram,
            head_mix: HcMixWeights::from_model(m, "output_hc", &dims.hc)?,
            output: Matrix::from_model(m, "output.weight")?,
            dims,
        };
        let d = &model.dims;
        if model.tok_embd.cols != d.n_embd
            || model.output.cols != d.n_embd
            || model.output.rows != d.n_vocab
            || model.head_mix.has_inject(&d.hc)
        {
            return Err(WeightError::Shape {
                name: "token_embd/output/output_hc".into(),
                msg: format!("does not match n_embd {} n_vocab {}", d.n_embd, d.n_vocab),
            });
        }
        Ok(model)
    }

    pub fn new_state(&self) -> State {
        State {
            layers: self
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    Mixer::Recurrent(_) => {
                        LayerState::Recurrent(DeltaNetState::new(&self.dims.delta))
                    }
                    Mixer::Sparse(..) => LayerState::Sparse(QsaCache::default()),
                })
                .collect(),
            engram: self.dims.engram.as_ref().map(|(_, p)| EngramState::new(p)),
            pos: 0,
        }
    }

    /// Runs token `tok` at position `state.pos`. Writes the final residual `h` (`count × n_embd`,
    /// the MTP block's input) and the normalized output `norm` (`n_embd`, the input of
    /// [`Model::logits`]). `on_layer(il, residual)` sees the residual after each layer.
    pub fn forward_token(
        &self,
        state: &mut State,
        tok: u32,
        h: &mut [f32],
        norm: &mut [f32],
        mut on_layer: impl FnMut(usize, &[f32]),
    ) -> Result<(), WeightError> {
        let d = &self.dims;
        let n = d.n_embd;
        let mut e = vec![0.0; n];
        self.tok_embd.row(tok as usize, &mut e)?;
        h.copy_from_slice(&hc::init(&d.hc, &e));
        for (il, ls) in state.layers.iter_mut().enumerate() {
            let es = state.engram.as_mut();
            self.layer_step(il, ls, es, tok, h)?;
            on_layer(il, h);
        }
        hc::mix(&d.hc, &self.head_mix, h, norm)?;
        state.pos += 1;
        Ok(())
    }

    /// Main layer `il` on the residual `h` of token `tok`, with that layer's state (and the
    /// Engram state, used only on the Engram layer).
    pub fn layer_step(
        &self,
        il: usize,
        ls: &mut LayerState,
        es: Option<&mut EngramState>,
        tok: u32,
        h: &mut [f32],
    ) -> Result<(), WeightError> {
        let d = &self.dims;
        let layer = &self.layers[il];
        let (mut x, mut y) = (vec![0.0; d.n_embd], vec![0.0; d.n_embd]);
        if let (Some((el, p)), Some(w), Some(es)) = (&d.engram, &self.engram, es)
            && *el == il
        {
            engram::forward_token(p, w, tok, es, h)?;
        }
        let inject = hc::mix(&d.hc, &layer.attn_mix, h, &mut x)?.ok_or_else(|| no_inject(il))?;
        match (&layer.mixer, ls) {
            (Mixer::Recurrent(w), LayerState::Recurrent(s)) => {
                deltanet::forward_token(&d.delta, w, &x, s, &mut y)?
            }
            (Mixer::Sparse(ad, w), LayerState::Sparse(c)) => {
                qsa::forward_token(ad, w, &x, c, &mut y)?
            }
            _ => unreachable!("state built by new_state"),
        }
        hc::combine(&d.hc, h, &y, &inject);
        let inject = hc::mix(&d.hc, &layer.ffn_mix, h, &mut x)?.ok_or_else(|| no_inject(il))?;
        moe::forward(&d.moe, &layer.ffn, &x, &mut y)?;
        hc::combine(&d.hc, h, &y, &inject);
        Ok(())
    }

    /// Vocabulary logits from the normalized output.
    pub fn logits(&self, norm: &[f32], out: &mut [f32]) -> Result<(), WeightError> {
        self.output.matvec(norm, out)
    }
}

fn no_inject(il: usize) -> WeightError {
    WeightError::Shape {
        name: format!("blk.{il}.hc_*_down_inject"),
        msg: "a layer mixer needs inject rows".into(),
    }
}

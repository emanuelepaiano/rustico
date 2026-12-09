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

use rustico_model::ModelConfig;
use rustico_model::qwen4exp::{MixerViews, ModelViews};

use super::deltanet::{self, DeltaNetState, DeltaNetWeights};
use super::engram::{self, EngramState, EngramWeights};
use super::hc::{self, HcMixWeights};
use super::moe::{self, MoeWeights};
use super::qsa::{self, QsaCache, QsaDims, QsaWeights};
use super::{Matrix, WeightError};

pub use rustico_model::qwen4exp::Dims;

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
        Self::from_views(&rustico_model::qwen4exp::load(m, c)?)
    }

    /// Prepares the views (`rustico_model::qwen4exp::load` checks their shapes).
    pub fn from_views(v: &ModelViews<'a>) -> Result<Self, WeightError> {
        let mut layers = Vec::with_capacity(v.layers.len());
        for l in &v.layers {
            let mixer = match &l.mixer {
                MixerViews::Recurrent(w) => Mixer::Recurrent(DeltaNetWeights::from_views(w)?),
                MixerViews::Sparse(d, w) => Mixer::Sparse(*d, Box::new(QsaWeights::from_views(w)?)),
            };
            layers.push(Layer {
                attn_mix: HcMixWeights::from_views(&l.attn_mix)?,
                mixer,
                ffn_mix: HcMixWeights::from_views(&l.ffn_mix)?,
                ffn: MoeWeights::from_views(&l.ffn)?,
            });
        }
        Ok(Self {
            dims: v.dims.clone(),
            tok_embd: Matrix::from_view(&v.tok_embd)?,
            layers,
            engram: v
                .engram
                .as_ref()
                .map(EngramWeights::from_views)
                .transpose()?,
            head_mix: HcMixWeights::from_views(&v.head_mix)?,
            output: Matrix::from_view(&v.output)?,
        })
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

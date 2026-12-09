//! Dimensions and weight views of the model's blocks (`qwen4exp`, ADR-002).
//!
//! The dimensions come from `ModelConfig` (`rustico_model::qwen4exp::Dims`); the views from the
//! GGUF tensors (`rustico_model::qwen4exp::load_*`, which also checks their shapes). Backends
//! prepare the views in their own format.

use crate::QTensor;

/// Rotary embedding parameters (`ggml_rope_multi` with no YaRN scaling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    /// Rotated dimensions at the start of each head (the rest pass through).
    pub n_dims: usize,
    pub freq_base: f32,
    /// Multimodal sections (t, h, w, e) in rotation pairs; all zero means plain NeoX RoPE.
    pub sections: [u32; 4],
    /// Interleaved M-RoPE (Qwen3-VL style) instead of contiguous sections.
    pub interleaved: bool,
}

/// Hyper-connections: `count` residual streams of `n_embd`, mixed through a low-rank projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcDims {
    pub n_embd: usize,
    pub count: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcDims {
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }
}

/// Gated DeltaNet (linear attention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNetDims {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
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

/// Sparse attention with a k-pool indexer (QSA).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaDims {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope: Rope,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    /// Keys pooled per block (the layer's compress ratio).
    pub kpool: usize,
    /// Positions attended at most (blocks: `top_k / kpool`).
    pub top_k: usize,
}

impl QsaDims {
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeDims {
    pub n_expert: usize,
    pub n_used: usize,
}

/// Engram (hashed n-gram memory, D-015).
#[derive(Clone, Debug, PartialEq)]
pub struct EngramParams {
    pub n_embd: usize,
    pub count: usize,
    pub eps: f32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// Token that cuts the n-gram window.
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u32>,
    pub vocab_sizes: Vec<u32>,
}

impl EngramParams {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }
    /// Conv inputs kept per channel.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// MTP block (`blk.{n_layer}`): its own mixers, one sparse-attention layer and an MoE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpDims {
    pub hc: HcDims,
    pub attn: QsaDims,
    pub moe: MoeDims,
}

/// Hyper-connection mixer: per-stream norm, low-rank down (with `count` inject rows on the layer
/// mixers, none on the final one) and up projections.
#[derive(Clone, Copy, Debug)]
pub struct HcMixViews<'m> {
    pub norm: QTensor<'m>,
    pub down: QTensor<'m>,
    pub up: QTensor<'m>,
}

impl HcMixViews<'_> {
    pub fn has_inject(&self, d: &HcDims) -> bool {
        self.down.rows == d.low_rank + d.count
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DeltaNetViews<'m> {
    /// Fused q|k|v|z projection.
    pub qkvz: QTensor<'m>,
    pub beta_alpha: QTensor<'m>,
    pub conv1d: QTensor<'m>,
    pub dt_bias: QTensor<'m>,
    pub a: QTensor<'m>,
    pub norm: QTensor<'m>,
    pub out: QTensor<'m>,
}

#[derive(Clone, Copy, Debug)]
pub struct QsaViews<'m> {
    /// Fused q|gate projection.
    pub q: QTensor<'m>,
    pub k: QTensor<'m>,
    pub v: QTensor<'m>,
    pub q_norm: QTensor<'m>,
    pub k_norm: QTensor<'m>,
    pub o: QTensor<'m>,
    pub idx_q: QTensor<'m>,
    pub idx_k: QTensor<'m>,
    pub idx_q_norm: QTensor<'m>,
    pub idx_k_norm: QTensor<'m>,
}

#[derive(Clone, Copy, Debug)]
pub struct SharedExpertViews<'m> {
    pub up: QTensor<'m>,
    pub gate: QTensor<'m>,
    pub down: QTensor<'m>,
    /// Scalar gate of the shared expert (one row).
    pub gate_inp: QTensor<'m>,
}

#[derive(Clone, Copy, Debug)]
pub struct MoeViews<'m> {
    pub router: QTensor<'m>,
    /// Routed experts, 3-D: matrix `e` is expert `e`.
    pub up: QTensor<'m>,
    pub gate: QTensor<'m>,
    pub down: QTensor<'m>,
    pub shared: Option<SharedExpertViews<'m>>,
}

#[derive(Clone, Copy, Debug)]
pub struct EngramViews<'m> {
    /// Hashed n-gram table (`per_layer_token_embd`), one row per hash bucket.
    pub table: QTensor<'m>,
    pub key: QTensor<'m>,
    pub value: QTensor<'m>,
    pub norm_key: QTensor<'m>,
    pub norm_query: QTensor<'m>,
    pub norm_conv: QTensor<'m>,
    pub conv1d: QTensor<'m>,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpViews<'m> {
    pub tok_embd: QTensor<'m>,
    pub enorm: QTensor<'m>,
    pub hnorm: QTensor<'m>,
    pub eh_proj: QTensor<'m>,
    pub attn_mix: HcMixViews<'m>,
    pub attn: QsaViews<'m>,
    pub ffn_mix: HcMixViews<'m>,
    pub ffn: MoeViews<'m>,
    pub head_mix: HcMixViews<'m>,
    pub output: QTensor<'m>,
}

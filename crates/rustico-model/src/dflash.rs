//! The DFlash 2 block drafter (GGUF arch `dflash2`, written by `rustico convert-dflash`).
//!
//! [`DFlashConfig`] comes from the GGUF metadata only (keys `dflash2.*`, the same contract as
//! `DFlashConfig::load` of B-Line, `src/arch/common/dflash.cpp`, Apache-2.0); [`load`] maps
//! every tensor with its expected shape. The drafter's own arithmetic lives in
//! `rustico_cpu::reference::dflash`.
//!
//! What the drafter is (RadixArk's `Qwen4-35B-A3B-Dflash2`, Apache-2.0): five Qwen3-style
//! decoder layers that draft a whole block of `block_size` rows in one pass. Row 0 holds the last
//! verified token (the anchor), rows 1.. the mask token; the attention reads the block itself
//! (causal) and the "context", the target's features at the target layers `target_layers` of
//! every verified position in a sliding window. Each sublayer is wrapped in a two-tap grouped
//! convolution whose kernel is partly projected from the sublayer's input; the drafts come from
//! the target's `lm_head` (top `selector_top_k` per row) and a candidate selector with two
//! codebooks that walks from the anchor.

use rustico_backend::{QTensor, ViewError};
use rustico_gguf::{GgufHeader, GgufModel, Value};

use crate::ConfigError;

/// The GGUF architecture name.
pub const ARCH: &str = "dflash2";

/// The drafter's hyper-parameters (`dflash2.*` metadata).
#[derive(Debug, Clone, PartialEq)]
pub struct DFlashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f32,
    /// Context positions a block row reads at most (sliding window).
    pub window: usize,
    /// Block row `j` reads block rows `0..=j` only (RadixArk's drafter); else every block row.
    pub causal: bool,
    pub rope_theta: f32,
    pub vocab: usize,
    /// Rows of a block: the anchor and `block - 1` drafts.
    pub block: usize,
    /// Target layers (0-based) whose features the drafter reads, in feature order.
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub sel_rank: usize,
    pub sel_topk: usize,
}

impl DFlashConfig {
    pub fn from_gguf(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h.architecture().unwrap_or_default();
        if arch != ARCH {
            return Err(ConfigError::UnsupportedArch(arch.into()));
        }
        let key = |n: &str| format!("{ARCH}.{n}");
        let get = |n: &str| h.get(&key(n)).ok_or_else(|| ConfigError::Missing(key(n)));
        let invalid = |n: &str, msg: String| ConfigError::Invalid { key: key(n), msg };
        let uint = |n: &str| -> Result<usize, ConfigError> {
            let v = get(n)?;
            v.as_u64()
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| invalid(n, format!("expected a positive integer, got {v:?}")))
        };
        let float = |n: &str| -> Result<f32, ConfigError> {
            let v = get(n)?;
            v.as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| invalid(n, format!("expected a number, got {v:?}")))
        };
        let causal = get("attention.causal")?
            .as_bool()
            .ok_or_else(|| invalid("attention.causal", "expected a bool".into()))?;
        let target_layers = match get("target_layers")? {
            Value::Array(_, a) if !a.is_empty() => a
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| invalid("target_layers", format!("element {v:?}")))
                })
                .collect::<Result<Vec<_>, _>>()?,
            v => return Err(invalid("target_layers", format!("{v:?}"))),
        };
        let mask = get("mask_token_id")?;
        let c = Self {
            hidden: uint("embedding_length")?,
            layers: uint("block_count")?,
            q_heads: uint("attention.head_count")?,
            kv_heads: uint("attention.head_count_kv")?,
            head_dim: uint("attention.key_length")?,
            inter: uint("feed_forward_length")?,
            eps: float("attention.layer_norm_rms_epsilon")?,
            window: uint("attention.sliding_window")?,
            causal,
            rope_theta: float("rope.freq_base")?,
            vocab: uint("vocab_size")?,
            block: uint("block_size")?,
            target_layers,
            mask_token: mask
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| invalid("mask_token_id", format!("{mask:?}")))?,
            conv_taps: uint("conv_kernel_size")?,
            conv_group: uint("conv_group_size")?,
            sel_rank: uint("selector_rank")?,
            sel_topk: uint("selector_top_k")?,
        };
        if uint("attention.value_length")? != c.head_dim {
            return Err(invalid(
                "attention.value_length",
                "differs from key_length".into(),
            ));
        }
        c.check().map_err(|(n, m)| invalid(n, m))?;
        Ok(c)
    }

    /// The invariants the arithmetic relies on (key name, message).
    fn check(&self) -> Result<(), (&'static str, String)> {
        let need =
            |ok: bool, k: &'static str, m: &str| if ok { Ok(()) } else { Err((k, m.into())) };
        need(
            self.conv_taps == 2,
            "conv_kernel_size",
            "only 2 taps are implemented",
        )?;
        need(
            self.hidden % self.conv_group == 0,
            "conv_group_size",
            "must divide embedding_length",
        )?;
        need(
            self.q_heads % self.kv_heads == 0,
            "attention.head_count_kv",
            "must divide head_count",
        )?;
        need(
            self.head_dim % 2 == 0,
            "attention.key_length",
            "must be even (rotary halves)",
        )?;
        need(
            (2..=64).contains(&self.block),
            "block_size",
            "must be 2..=64",
        )?;
        need(self.window >= 2, "attention.sliding_window", "must be ≥ 2")?;
        need(
            (self.mask_token as usize) < self.vocab,
            "mask_token_id",
            "past vocab_size",
        )?;
        need(
            self.sel_topk <= self.vocab,
            "selector_top_k",
            "past vocab_size",
        )
    }

    /// Width of the feature row of one position: `target_layers × hidden`.
    pub fn feature_width(&self) -> usize {
        self.target_layers.len() * self.hidden
    }

    /// Columns of a convolution's kernel projection: 2 sides × taps × groups.
    pub fn conv_proj_rows(&self) -> usize {
        2 * self.conv_taps * (self.hidden / self.conv_group)
    }

    /// Checks the drafter against its target (`hidden`, vocabulary, layers).
    pub fn check_target(
        &self,
        n_embd: usize,
        n_vocab: usize,
        n_layer: usize,
    ) -> Result<(), String> {
        if self.hidden != n_embd || self.vocab != n_vocab {
            return Err(format!(
                "drafter hidden {} / vocabulary {} differ from the target's {n_embd} / {n_vocab}",
                self.hidden, self.vocab
            ));
        }
        // the feature of layer L is read at the input of layer L + 1
        if let Some(&l) = self.target_layers.iter().find(|&&l| l + 1 >= n_layer) {
            return Err(format!(
                "target layer {l} has no layer after it (the target has {n_layer})"
            ));
        }
        Ok(())
    }
}

/// One decoder layer of the drafter (`blk.{l}.*`).
pub struct DFlashLayerViews<'m> {
    pub attn_norm: QTensor<'m>,
    pub ffn_norm: QTensor<'m>,
    pub q_norm: QTensor<'m>,
    pub k_norm: QTensor<'m>,
    pub q: QTensor<'m>,
    pub k: QTensor<'m>,
    pub v: QTensor<'m>,
    pub o: QTensor<'m>,
    pub gate: QTensor<'m>,
    pub up: QTensor<'m>,
    pub down: QTensor<'m>,
    /// `[2 × taps × groups, hidden]`: the dynamic kernels of the prepare (side 0) and finish
    /// (side 1) convolutions, from the sublayer's normed input.
    pub attn_conv_proj: QTensor<'m>,
    /// `[2 sides][taps][hidden]`.
    pub attn_conv_base: QTensor<'m>,
    pub ffn_conv_proj: QTensor<'m>,
    pub ffn_conv_base: QTensor<'m>,
}

/// Every tensor of the drafter, borrowed from the GGUF mapping.
pub struct DFlashViews<'m> {
    pub config: DFlashConfig,
    /// `[hidden, features × hidden]`.
    pub fc: QTensor<'m>,
    pub hidden_norm: QTensor<'m>,
    pub output_norm: QTensor<'m>,
    /// `[rank, hidden]`.
    pub sel_proj: QTensor<'m>,
    /// `[vocab, rank]` each.
    pub pred_codebook: QTensor<'m>,
    pub succ_codebook: QTensor<'m>,
    pub layers: Vec<DFlashLayerViews<'m>>,
}

/// Maps the drafter of `m` (config from its metadata, every tensor shape checked).
pub fn load(m: &GgufModel) -> Result<DFlashViews<'_>, LoadError> {
    let c = DFlashConfig::from_gguf(m.header())?;
    let t = |name: &str, cols: usize, rows: usize| -> Result<QTensor<'_>, ViewError> {
        let v = QTensor::from_model(m, name)?;
        // a matrix as `[cols, rows]`, a vector as any shape of `cols` values
        if (v.cols, v.rows, v.n) == (cols, rows, 1) || (rows == 1 && v.len() == cols) {
            Ok(v)
        } else {
            Err(ViewError::Shape {
                name: name.into(),
                msg: format!(
                    "[{}, {}, {}], expected [{cols}, {rows}]",
                    v.cols, v.rows, v.n
                ),
            })
        }
    };
    let (h, d) = (c.hidden, c.head_dim);
    let (q, kv, i) = (c.q_heads * d, c.kv_heads * d, c.inter);
    let conv = c.conv_proj_rows();
    // the base kernels may be stored as [hidden, taps, 2] (3-D): only the element count matters
    let base = |name: &str| -> Result<QTensor<'_>, ViewError> {
        let v = QTensor::from_model(m, name)?;
        if v.len() == 2 * c.conv_taps * h && v.cols == h {
            Ok(v)
        } else {
            Err(ViewError::Shape {
                name: name.into(),
                msg: format!("{} values, expected 2 × {} × {h}", v.len(), c.conv_taps),
            })
        }
    };
    let mut layers = Vec::with_capacity(c.layers);
    for l in 0..c.layers {
        let n = |s: &str| format!("blk.{l}.{s}");
        layers.push(DFlashLayerViews {
            attn_norm: t(&n("attn_norm.weight"), h, 1)?,
            ffn_norm: t(&n("ffn_norm.weight"), h, 1)?,
            q_norm: t(&n("attn_q_norm.weight"), d, 1)?,
            k_norm: t(&n("attn_k_norm.weight"), d, 1)?,
            q: t(&n("attn_q.weight"), h, q)?,
            k: t(&n("attn_k.weight"), h, kv)?,
            v: t(&n("attn_v.weight"), h, kv)?,
            o: t(&n("attn_output.weight"), q, h)?,
            gate: t(&n("ffn_gate.weight"), h, i)?,
            up: t(&n("ffn_up.weight"), h, i)?,
            down: t(&n("ffn_down.weight"), i, h)?,
            attn_conv_proj: t(&n("attn_conv_proj.weight"), h, conv)?,
            attn_conv_base: base(&n("attn_conv_base"))?,
            ffn_conv_proj: t(&n("ffn_conv_proj.weight"), h, conv)?,
            ffn_conv_base: base(&n("ffn_conv_base"))?,
        });
    }
    Ok(DFlashViews {
        fc: t("fc.weight", c.feature_width(), h)?,
        hidden_norm: t("hidden_norm.weight", h, 1)?,
        output_norm: t("output_norm.weight", h, 1)?,
        sel_proj: t("selector.proj.weight", h, c.sel_rank)?,
        pred_codebook: t("selector.pred_codebook.weight", c.sel_rank, c.vocab)
            .or_else(|_| t("selector.pred_codebook", c.sel_rank, c.vocab))?,
        succ_codebook: t("selector.succ_codebook.weight", c.sel_rank, c.vocab)
            .or_else(|_| t("selector.succ_codebook", c.sel_rank, c.vocab))?,
        layers,
        config: c,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    View(#[from] ViewError),
}

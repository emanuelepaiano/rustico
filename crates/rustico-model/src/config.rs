//! `ModelConfig`: every model hyper-parameter, read from GGUF metadata (never hardcoded).
//!
//! Keys and validation rules for `qwen4exp` follow `src/models/qwen4exp.cpp`
//! (`load_arch_hparams`) in llama.cpp (MIT), commit 5c28615b8.

use rustico_gguf::{GgufHeader, GgufModel, Value};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("missing metadata key {0:?}")]
    Missing(String),
    #[error("metadata key {key:?}: {msg}")]
    Invalid { key: String, msg: String },
    #[error("unsupported architecture {0:?}")]
    UnsupportedArch(String),
    #[error("tensor {name:?}: {msg}")]
    Tensor { name: String, msg: String },
}

pub type Result<T> = std::result::Result<T, ConfigError>;

/// What a transformer layer uses as token mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet (linear attention with recurrent state).
    Recurrent,
    /// Qwen sparse attention with an indexer; keys pooled by `compress_ratio`.
    SparseAttention { compress_ratio: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    pub freq_base: f32,
    /// Rotated dimensions per head (partial rotary).
    pub n_dims: u32,
    /// mRoPE sections (temporal, height, width, extra).
    pub sections: [u32; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub n_expert: u32,
    pub n_expert_used: u32,
    /// Routed expert FFN width, per layer (all layers incl. MTP).
    pub ff_expert: Vec<u32>,
    pub ff_shared: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SsmConfig {
    pub conv_kernel: u32,
    pub inner_size: u32,
    pub state_size: u32,
    pub time_step_rank: u32,
    pub group_count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HyperConnConfig {
    /// Number of residual streams (each `n_embd` wide).
    pub count: u32,
    pub low_rank: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexerConfig {
    pub n_head: u32,
    pub head_dim: u32,
    /// Token budget selected per query.
    pub top_k: u32,
    /// Shared compress ratio of all sparse-attention layers (0 if there are none).
    pub kpool: u32,
}

/// Engram n-gram hash embedding (`ple` in llama.cpp).
#[derive(Debug, Clone, PartialEq)]
pub struct EngramConfig {
    /// Layer (0-based) where the embedding is injected.
    pub layer: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    /// `(ngram_size - 1) * heads_per_ngram`.
    pub n_heads: u32,
    /// Row width of the table (`embedding_length_per_layer_input`).
    pub head_dim: u32,
    pub conv_kernel: u32,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

impl EngramConfig {
    /// Token used as padding for n-grams at the start of a sequence.
    pub fn embd_token(&self) -> u32 {
        self.image_token_id.unwrap_or(self.eos_token_id)
    }

    /// Rows addressed by the heads (the stored table may be padded beyond this).
    pub fn n_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&o, &n)| o as u64 + n as u64)
            .max()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: String,
    pub name: Option<String>,
    /// `block_count`: main layers + MTP (nextn) layers.
    pub n_layer_all: u32,
    /// MTP layers, stored after the main ones.
    pub n_nextn: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    pub n_ctx_train: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub rms_eps: f32,
    pub rope: RopeConfig,
    pub moe: MoeConfig,
    pub ssm: SsmConfig,
    pub hyper_conn: HyperConnConfig,
    pub indexer: IndexerConfig,
    /// Token mixer of every layer (`n_layer_all` entries).
    pub layers: Vec<LayerKind>,
    pub engram: Option<EngramConfig>,
}

/// Reads `<arch>.<name>` keys with uniform error messages.
pub(crate) struct Meta<'a> {
    pub(crate) h: &'a GgufHeader,
    pub(crate) arch: &'a str,
}

impl Meta<'_> {
    pub(crate) fn key(&self, name: &str) -> String {
        format!("{}.{name}", self.arch)
    }

    pub(crate) fn opt(&self, name: &str) -> Option<&Value> {
        self.h.get(&self.key(name))
    }

    pub(crate) fn invalid(&self, name: &str, msg: impl Into<String>) -> ConfigError {
        ConfigError::Invalid {
            key: self.key(name),
            msg: msg.into(),
        }
    }

    pub(crate) fn u32(&self, name: &str) -> Result<u32> {
        self.opt_u32(name)?
            .ok_or_else(|| ConfigError::Missing(self.key(name)))
    }

    pub(crate) fn opt_u32(&self, name: &str) -> Result<Option<u32>> {
        match self.opt(name) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .map(Some)
                .ok_or_else(|| self.invalid(name, format!("expected u32, got {v:?}"))),
        }
    }

    pub(crate) fn nonzero(&self, name: &str) -> Result<u32> {
        let v = self.u32(name)?;
        if v == 0 {
            return Err(self.invalid(name, "must be greater than zero"));
        }
        Ok(v)
    }

    pub(crate) fn f32(&self, name: &str) -> Result<f32> {
        let v = self
            .opt(name)
            .ok_or_else(|| ConfigError::Missing(self.key(name)))?;
        v.as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| self.invalid(name, format!("expected float, got {v:?}")))
    }

    pub(crate) fn array(&self, name: &str) -> Result<Option<&[Value]>> {
        match self.opt(name) {
            None => Ok(None),
            Some(v) => v
                .as_array()
                .map(|(_, a)| Some(a))
                .ok_or_else(|| self.invalid(name, "expected an array")),
        }
    }

    pub(crate) fn u64_array(&self, name: &str) -> Result<Option<Vec<u64>>> {
        let Some(a) = self.array(name)? else {
            return Ok(None);
        };
        a.iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| self.invalid(name, format!("non-integer element {v:?}")))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// A scalar applied to every layer, or an array with one entry per layer.
    pub(crate) fn u32_per_layer(&self, name: &str, n: usize) -> Result<Option<Vec<u32>>> {
        let is_array = matches!(self.opt(name), Some(Value::Array(..)));
        if is_array && let Some(a) = self.u64_array(name)? {
            if a.len() != n {
                return Err(self.invalid(name, format!("{} entries, expected {n}", a.len())));
            }
            return a
                .into_iter()
                .map(|x| u32::try_from(x).map_err(|_| self.invalid(name, "value exceeds u32")))
                .collect::<Result<Vec<_>>>()
                .map(Some);
        }
        Ok(self.opt_u32(name)?.map(|v| vec![v; n]))
    }
}

impl ModelConfig {
    /// Build and validate the configuration from GGUF metadata.
    pub fn from_header(h: &GgufHeader) -> Result<Self> {
        let arch = h
            .architecture()
            .ok_or_else(|| ConfigError::Missing("general.architecture".into()))?;
        match arch {
            "qwen4exp" => Self::qwen4exp(h, arch),
            other => Err(ConfigError::UnsupportedArch(other.into())),
        }
    }

    fn qwen4exp(h: &GgufHeader, arch: &str) -> Result<Self> {
        let m = Meta { h, arch };
        let n_layer_all = m.nonzero("block_count")?;
        let n_nextn = m.opt_u32("nextn_predict_layers")?.unwrap_or(0);
        if n_nextn >= n_layer_all {
            return Err(m.invalid("nextn_predict_layers", "not smaller than block_count"));
        }
        let n = n_layer_all as usize;
        let n_embd = m.nonzero("embedding_length")?;

        let n_vocab = match h.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
            Some((_, toks)) => toks.len() as u32,
            None => return Err(ConfigError::Missing("tokenizer.ggml.tokens".into())),
        };

        let sections_v = m
            .u64_array("rope.dimension_sections")?
            .ok_or_else(|| ConfigError::Missing(m.key("rope.dimension_sections")))?;
        if sections_v.is_empty() || sections_v.len() > 4 {
            return Err(m.invalid("rope.dimension_sections", "expected 1 to 4 entries"));
        }
        let mut sections = [0u32; 4];
        for (s, v) in sections.iter_mut().zip(&sections_v) {
            *s = u32::try_from(*v)
                .map_err(|_| m.invalid("rope.dimension_sections", "value exceeds u32"))?;
        }
        let rope = RopeConfig {
            freq_base: m.f32("rope.freq_base")?,
            n_dims: m.nonzero("rope.dimension_count")?,
            sections,
        };

        let n_expert = m.nonzero("expert_count")?;
        let n_expert_used = m.nonzero("expert_used_count")?;
        if n_expert_used > n_expert {
            return Err(m.invalid("expert_used_count", "greater than expert_count"));
        }
        let moe = MoeConfig {
            n_expert,
            n_expert_used,
            ff_expert: m
                .u32_per_layer("expert_feed_forward_length", n)?
                .ok_or_else(|| ConfigError::Missing(m.key("expert_feed_forward_length")))?,
            ff_shared: m.opt_u32("expert_shared_feed_forward_length")?.unwrap_or(0),
        };

        let ssm = SsmConfig {
            conv_kernel: m.nonzero("ssm.conv_kernel")?,
            inner_size: m.nonzero("ssm.inner_size")?,
            state_size: m.nonzero("ssm.state_size")?,
            time_step_rank: m.nonzero("ssm.time_step_rank")?,
            group_count: m.nonzero("ssm.group_count")?,
        };

        let hc_count = m.u32("hyper_connection.count")?;
        if hc_count <= 1 {
            return Err(m.invalid("hyper_connection.count", "must be greater than one"));
        }
        let hyper_conn = HyperConnConfig {
            count: hc_count,
            low_rank: m.nonzero("hyper_connection.low_rank")?,
        };

        // Layer kinds: explicit `attention.recurrent_layers`, else every interval-th layer of
        // the main stack is full attention.
        let recurrent: Vec<bool> = match m.array("attention.recurrent_layers")? {
            Some(a) => {
                if a.len() != n {
                    return Err(m.invalid(
                        "attention.recurrent_layers",
                        format!("{} entries, expected {n}", a.len()),
                    ));
                }
                a.iter()
                    .map(|v| {
                        v.as_bool().ok_or_else(|| {
                            m.invalid("attention.recurrent_layers", "expected bools")
                        })
                    })
                    .collect::<Result<_>>()?
            }
            None => {
                let interval = m.opt_u32("full_attention_interval")?.unwrap_or(4);
                if interval == 0 {
                    return Err(m.invalid("full_attention_interval", "must be greater than zero"));
                }
                (0..n_layer_all)
                    .map(|i| i < n_layer_all - n_nextn && (i + 1) % interval != 0)
                    .collect()
            }
        };
        let ratios = m
            .u32_per_layer("attention.compress_ratios", n)?
            .unwrap_or_else(|| vec![0; n]);
        let mut kpool = 0;
        for &r in &ratios {
            if r != 0 {
                if kpool != 0 && r != kpool {
                    return Err(m.invalid(
                        "attention.compress_ratios",
                        format!(
                            "sparse-attention layers must share one ratio, got {kpool} and {r}"
                        ),
                    ));
                }
                kpool = r;
            }
        }
        let indexer = IndexerConfig {
            n_head: m.nonzero("attention.indexer.head_count")?,
            head_dim: m.nonzero("attention.indexer.key_length")?,
            top_k: m.nonzero("attention.indexer.top_k")?,
            kpool,
        };
        if kpool == 1 || (kpool > 0 && indexer.top_k % kpool != 0) {
            return Err(m.invalid(
                "attention.compress_ratios",
                format!(
                    "need a ratio above 1 that divides the indexer budget {}, got {kpool}",
                    indexer.top_k
                ),
            ));
        }
        let layers = recurrent
            .iter()
            .zip(&ratios)
            .map(|(&rec, &ratio)| {
                if rec {
                    LayerKind::Recurrent
                } else {
                    LayerKind::SparseAttention {
                        compress_ratio: ratio,
                    }
                }
            })
            .collect();

        let head_dim_k = m.nonzero("attention.key_length")?;
        let cfg = ModelConfig {
            arch: arch.to_string(),
            name: h.get_str("general.name").map(str::to_owned),
            n_layer_all,
            n_nextn,
            n_embd,
            n_vocab,
            n_ctx_train: m.nonzero("context_length")?,
            n_head: m.nonzero("attention.head_count")?,
            n_head_kv: m.nonzero("attention.head_count_kv")?,
            head_dim_k,
            head_dim_v: m.opt_u32("attention.value_length")?.unwrap_or(head_dim_k),
            rms_eps: m.f32("attention.layer_norm_rms_epsilon")?,
            rope,
            moe,
            ssm,
            hyper_conn,
            indexer,
            layers,
            engram: Self::engram(&m, n_layer_all)?,
        };
        if cfg.n_head % cfg.n_head_kv != 0 {
            return Err(m.invalid("attention.head_count_kv", "does not divide head_count"));
        }
        if let Some(e) = &cfg.engram
            && cfg.layers[e.layer as usize] != LayerKind::Recurrent
        {
            return Err(m.invalid(
                "ple.layers",
                format!("Engram layer {} is not a linear-attention layer", e.layer),
            ));
        }
        Ok(cfg)
    }

    fn engram(m: &Meta, n_layer_all: u32) -> Result<Option<EngramConfig>> {
        let Some(layers) = m.u64_array("ple.layers")? else {
            return Ok(None);
        };
        let layer = match layers.as_slice() {
            [] => return Ok(None),
            [l] if *l < n_layer_all as u64 => *l as u32,
            [l] => return Err(m.invalid("ple.layers", format!("layer {l} out of range"))),
            _ => return Err(m.invalid("ple.layers", "only one Engram layer is supported")),
        };
        let ngram_size = m.u32("ple.ngram_size")?;
        let heads_per_ngram = m.u32("ple.heads_per_ngram")?;
        if !(2..=8).contains(&ngram_size) {
            return Err(m.invalid("ple.ngram_size", format!("{ngram_size} out of range")));
        }
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        if n_heads == 0 {
            return Err(m.invalid("ple.heads_per_ngram", "must be greater than zero"));
        }
        let arr = |name: &str, min: usize| -> Result<Vec<u64>> {
            let a = m
                .u64_array(name)?
                .ok_or_else(|| ConfigError::Missing(m.key(name)))?;
            if a.len() < min {
                return Err(m.invalid(name, format!("{} entries, need at least {min}", a.len())));
            }
            Ok(a)
        };
        let layer_multipliers = arr("ple.layer_multipliers", ngram_size as usize)?;
        let offsets = arr("ple.head_offsets", n_heads as usize)?;
        let sizes = arr("ple.head_vocab_sizes", n_heads as usize)?;
        let mut head_offsets = Vec::with_capacity(n_heads as usize);
        let mut head_vocab_sizes = Vec::with_capacity(n_heads as usize);
        for h in 0..n_heads as usize {
            // Row indices are gathered as i32 (llama.cpp), keep the same limit.
            if sizes[h] == 0 || offsets[h] + sizes[h] > i32::MAX as u64 {
                return Err(m.invalid(
                    "ple.head_offsets",
                    format!("head {h} range does not fit an i32 row index"),
                ));
            }
            head_offsets.push(offsets[h] as u32);
            head_vocab_sizes.push(sizes[h] as u32);
        }
        Ok(Some(EngramConfig {
            layer,
            ngram_size,
            heads_per_ngram,
            n_heads,
            head_dim: m.nonzero("embedding_length_per_layer_input")?,
            conv_kernel: m.nonzero("ple.conv_kernel")?,
            eos_token_id: m.u32("ple.eos_token_id")?,
            image_token_id: m.opt_u32("ple.image_token_id")?.filter(|&t| t != 0),
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        }))
    }

    /// Main (non-MTP) layers.
    pub fn n_layer(&self) -> u32 {
        self.n_layer_all - self.n_nextn
    }

    /// Width of the hyper-connection residual stream.
    pub fn n_embd_hc(&self) -> u32 {
        self.hyper_conn.count * self.n_embd
    }

    /// Check that the tensors the config implies exist with the expected shapes.
    pub fn validate_tensors(&self, model: &GgufModel) -> Result<()> {
        let check = |name: &str, dims: &[u64]| -> Result<()> {
            let t = model.tensor(name).ok_or_else(|| ConfigError::Tensor {
                name: name.into(),
                msg: "missing".into(),
            })?;
            if t.dims != dims {
                return Err(ConfigError::Tensor {
                    name: name.into(),
                    msg: format!("shape {:?}, expected {dims:?}", t.dims),
                });
            }
            Ok(())
        };
        let (e, v) = (self.n_embd as u64, self.n_vocab as u64);
        check("token_embd.weight", &[e, v])?;
        if model.tensor("output.weight").is_some() {
            check("output.weight", &[e, v])?;
        }
        let ne = self.moe.n_expert as u64;
        let hc = self.n_embd_hc() as u64;
        let lr = self.hyper_conn.low_rank as u64;
        for (il, kind) in self.layers.iter().enumerate() {
            let p = |s: &str| format!("blk.{il}.{s}");
            let ff = self.moe.ff_expert[il] as u64;
            check(&p("ffn_gate_inp.weight"), &[e, ne])?;
            check(&p("ffn_gate_exps.weight"), &[e, ff, ne])?;
            check(&p("ffn_up_exps.weight"), &[e, ff, ne])?;
            check(&p("ffn_down_exps.weight"), &[ff, e, ne])?;
            check(&p("hc_attn_up.weight"), &[lr, hc])?;
            check(&p("hc_ffn_up.weight"), &[lr, hc])?;
            match kind {
                LayerKind::Recurrent => {
                    check(&p("ssm_out.weight"), &[self.ssm.inner_size as u64, e])?;
                }
                LayerKind::SparseAttention { .. } => {
                    let kv = (self.n_head_kv * self.head_dim_k) as u64;
                    check(&p("attn_k.weight"), &[e, kv])?;
                    check(
                        &p("attn_v.weight"),
                        &[e, (self.n_head_kv * self.head_dim_v) as u64],
                    )?;
                    check(
                        &p("indexer.k_proj.weight"),
                        &[e, self.indexer.head_dim as u64],
                    )?;
                }
            }
        }
        if let Some(g) = &self.engram {
            // The converter pads the table: at least the rows addressed by the heads.
            let name = "per_layer_token_embd.weight";
            let t = model.tensor(name).ok_or_else(|| ConfigError::Tensor {
                name: name.into(),
                msg: "missing".into(),
            })?;
            if t.dims.len() != 2 || t.dims[0] != g.head_dim as u64 || t.dims[1] < g.n_rows() {
                return Err(ConfigError::Tensor {
                    name: name.into(),
                    msg: format!(
                        "shape {:?}, expected [{}, >= {}]",
                        t.dims,
                        g.head_dim,
                        g.n_rows()
                    ),
                });
            }
        }
        Ok(())
    }
}

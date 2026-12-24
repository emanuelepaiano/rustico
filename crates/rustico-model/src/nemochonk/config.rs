//! `NemoChonkConfig`: hyper-parameters read from GGUF metadata.
//!
//! Keys, validation rules and tensor shapes follow `src/models/nemochonk.cpp` in llama.cpp (MIT),
//! commit 71cc0a444. Only the trunk is handled: the MTP head ships as a separate file.

use rustico_gguf::{GgufHeader, GgufModel, Value};

use crate::config::{ConfigError, Meta, Result};

/// Residual streams of the wide hyper-connection; the only value the graph supports.
const STREAMS: u32 = 3;
/// Householder steps per token in GDP layers. Fixed by the architecture, not stored in GGUF.
const HOUSEHOLDER: u32 = 3;
/// Clamp of the squared ReLU. Fixed by the architecture, not stored in GGUF.
const RELU_CLAMP: f32 = 16.0;
/// `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const GATING_SIGMOID: u32 = 2;

/// Token mixer of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated delta-net linear attention (no KV heads).
    Gdp,
    /// Multi-head attention with one KV head and an indexer.
    Attention,
}

/// Feed-forward part of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense {
        width: u32,
    },
    /// Routed experts on the latent space plus one shared expert of the same width.
    Moe {
        width: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcLayer {
    pub mixer: Mixer,
    pub ffn: Ffn,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkConfig {
    pub n_embd: u32,
    pub n_vocab: u32,
    pub n_ctx_train: u32,
    pub n_head: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    /// Epsilon of the indexer's LayerNorms.
    pub norm_eps: f32,
    pub layers: Vec<NcLayer>,

    pub n_expert: u32,
    pub n_expert_used: u32,
    pub latent_dim: u32,
    pub expert_scale: f32,
    pub expert_norm: bool,
    /// The router bias is added to the logits rather than to the sigmoid scores.
    pub router_bias_on_logits: bool,

    pub indexer_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_top_k: u32,

    pub conv_kernel: u32,
    pub ssm_groups: u32,
    pub ssm_state: u32,
    pub ssm_inner: u32,
    /// Lower bound of the decay, when the model sets one.
    pub ssm_decay_min: Option<f32>,
    pub householder: u32,
    pub relu_clamp: f32,
    pub streams: u32,
}

impl NemoChonkConfig {
    pub fn from_header(h: &GgufHeader) -> Result<Self> {
        let arch = h
            .architecture()
            .ok_or_else(|| ConfigError::Missing("general.architecture".into()))?;
        if arch != "nemochonk" {
            return Err(ConfigError::UnsupportedArch(arch.into()));
        }
        let m = Meta { h, arch };
        let exactly = |name: &str, want: u32| -> Result<u32> {
            let v = m.u32(name)?;
            if v != want {
                return Err(m.invalid(name, format!("{v}, only {want} is supported")));
            }
            Ok(v)
        };

        let n_layer = m.nonzero("block_count")? as usize;
        if m.opt_u32("nextn_predict_layers")?.unwrap_or(0) != 0 {
            return Err(m.invalid("nextn_predict_layers", "load the MTP head as a draft model"));
        }
        let per_layer = |name: &str| -> Result<Vec<u32>> {
            m.u32_per_layer(name, n_layer)?
                .ok_or_else(|| ConfigError::Missing(m.key(name)))
        };
        let n_head = m.nonzero("attention.head_count")?;
        let head_kv = per_layer("attention.head_count_kv")?;
        let ff = per_layer("feed_forward_length")?;
        let ff_exp = per_layer("expert_feed_forward_length")?;
        let layers = (0..n_layer)
            .map(|il| {
                let mixer = match head_kv[il] {
                    0 => Mixer::Gdp,
                    1 => Mixer::Attention,
                    n => {
                        return Err(m.invalid(
                            "attention.head_count_kv",
                            format!("layer {il}: {n} KV heads, expected 0 or 1"),
                        ));
                    }
                };
                let ffn = match (ff[il], ff_exp[il]) {
                    (0, 0) => Ffn::None,
                    (width, 0) => Ffn::Dense { width },
                    (0, width) => Ffn::Moe { width },
                    _ => {
                        return Err(m.invalid(
                            "expert_feed_forward_length",
                            format!("layer {il} is both dense and MoE"),
                        ));
                    }
                };
                Ok(NcLayer { mixer, ffn })
            })
            .collect::<Result<Vec<_>>>()?;

        let head_dim = m.nonzero("attention.key_length")?;
        exactly("attention.value_length", head_dim)?;

        let n_expert = m.nonzero("expert_count")?;
        let n_expert_used = m.nonzero("expert_used_count")?;
        if n_expert_used > n_expert {
            return Err(m.invalid("expert_used_count", "greater than expert_count"));
        }
        exactly("expert_shared_count", 1)?;
        exactly("expert_gating_func", GATING_SIGMOID)?;
        let expert_norm = match m.opt("expert_weights_norm") {
            Some(Value::Bool(b)) => *b,
            _ => return Err(m.invalid("expert_weights_norm", "expected a bool")),
        };
        let router_bias_on_logits = match m.opt("router_bias_space").and_then(Value::as_str) {
            Some("score") => false,
            Some("logit") => true,
            _ => return Err(m.invalid("router_bias_space", "expected \"score\" or \"logit\"")),
        };

        let ssm_groups = m.nonzero("ssm.group_count")?;
        if ssm_groups > 256 {
            return Err(m.invalid("ssm.group_count", "more than 256 groups"));
        }
        exactly("ssm.time_step_rank", ssm_groups)?;
        let ssm_decay_min = match m.opt("ssm.decay_min") {
            None => None,
            Some(_) => Some(m.f32("ssm.decay_min")?),
        };

        Ok(Self {
            n_embd: m.nonzero("embedding_length")?,
            n_vocab: m.nonzero("vocab_size")?,
            n_ctx_train: m.nonzero("context_length")?,
            n_head,
            head_dim,
            rms_eps: m.f32("attention.layer_norm_rms_epsilon")?,
            norm_eps: m.f32("attention.layer_norm_epsilon")?,
            layers,
            n_expert,
            n_expert_used,
            latent_dim: m.nonzero("moe_latent_size")?,
            expert_scale: m.f32("expert_weights_scale")?,
            expert_norm,
            router_bias_on_logits,
            indexer_heads: m.nonzero("attention.indexer.head_count")?,
            indexer_head_dim: m.nonzero("attention.indexer.key_length")?,
            indexer_top_k: m.nonzero("attention.indexer.top_k")?,
            conv_kernel: exactly("ssm.conv_kernel", 4)?,
            ssm_groups,
            ssm_state: exactly("ssm.state_size", 128)?,
            ssm_inner: exactly("ssm.inner_size", 64 * ssm_groups)?,
            ssm_decay_min,
            householder: HOUSEHOLDER,
            relu_clamp: RELU_CLAMP,
            streams: exactly("hyper_connection.count", STREAMS)?,
        })
    }

    /// Every tensor of the trunk file with its shape (GGUF order, `ne0` first).
    pub fn tensor_shapes(&self) -> Vec<(String, Vec<u64>)> {
        let e = self.n_embd as u64;
        let v = self.n_vocab as u64;
        let s = self.streams as u64;
        let r = self.householder as u64;
        let groups = self.ssm_groups as u64;
        let state = self.ssm_state as u64 * groups;
        let inner = self.ssm_inner as u64;
        let heads = self.n_head as u64;
        let hd = self.head_dim as u64;
        let latent = self.latent_dim as u64;
        let experts = self.n_expert as u64;
        let ih = self.indexer_heads as u64;
        let id = self.indexer_head_dim as u64;

        let mut out: Vec<(String, Vec<u64>)> = [
            ("token_embd.weight", vec![e, v]),
            ("output.weight", vec![e, v]),
            ("output_norm.weight", vec![e]),
            ("hc_head_read.weight", vec![s]),
        ]
        .map(|(n, d)| (n.to_string(), d))
        .into();

        for (il, layer) in self.layers.iter().enumerate() {
            let mut t = |name: &str, dims: &[u64]| {
                out.push((format!("blk.{il}.{name}"), dims.to_vec()));
            };
            let hc = |t: &mut dyn FnMut(&str, &[u64]), part: &str| {
                t(&format!("hc_{part}_read.weight"), &[s]);
                t(&format!("hc_{part}_write.weight"), &[s]);
                t(&format!("hc_{part}_mix.weight"), &[s, s]);
            };
            t("attn_norm.weight", &[e]);
            hc(&mut t, "attn");
            match layer.mixer {
                Mixer::Gdp => {
                    t("attn_q.weight", &[e, state]);
                    t("attn_k.weight", &[e, state * r]);
                    t("attn_v.weight", &[e, inner * r]);
                    t("attn_output.weight", &[inner, e]);
                    t("attn_gate.weight", &[e, inner]);
                    let channels = state + r * (state + inner);
                    t("ssm_conv1d.weight", &[self.conv_kernel as u64, channels]);
                    t("ssm_alpha.weight", &[e, groups]);
                    t("ssm_beta.weight", &[e, groups * r]);
                    t("ssm_a.weight", &[groups]);
                    t("ssm_dt.bias", &[groups]);
                    t("ssm_norm.weight", &[inner]);
                }
                Mixer::Attention => {
                    t("attn_q.weight", &[e, heads * hd]);
                    t("attn_k.weight", &[e, hd]);
                    t("attn_v.weight", &[e, hd]);
                    t("attn_output.weight", &[heads * hd, e]);
                    t("indexer.attn_k.weight", &[e, id]);
                    t("indexer.k_norm.weight", &[id]);
                    t("indexer.k_norm.bias", &[id]);
                    t("indexer.attn_q_b.weight", &[e, id * ih]);
                    t("indexer.q_norm.weight", &[e]);
                    t("indexer.q_norm.bias", &[e]);
                    t("indexer.proj.weight", &[e, ih]);
                }
            }
            match layer.ffn {
                Ffn::None => {}
                Ffn::Dense { width } => {
                    t("ffn_norm.weight", &[e]);
                    hc(&mut t, "ffn");
                    t("ffn_up.weight", &[e, width as u64]);
                    t("ffn_down.weight", &[width as u64, e]);
                }
                Ffn::Moe { width } => {
                    let f = width as u64;
                    t("ffn_norm.weight", &[e]);
                    hc(&mut t, "ffn");
                    t("hc_moe_read.weight", &[s]);
                    t("ffn_pre_exp_norm.weight", &[e]);
                    t("ffn_routed_norm.weight", &[latent]);
                    t("ffn_gate_inp.weight", &[e, experts]);
                    t("exp_probs_b.bias", &[experts]);
                    t("ffn_latent_down.weight", &[e, latent]);
                    t("ffn_latent_up.weight", &[latent, e]);
                    t("ffn_up_exps.weight", &[latent, f, experts]);
                    t("ffn_down_exps.weight", &[f, latent, experts]);
                    t("ffn_up_shexp.weight", &[e, f]);
                    t("ffn_down_shexp.weight", &[f, e]);
                }
            }
        }
        out
    }

    /// Check that the tensors the config implies exist with the expected shapes.
    pub fn validate_tensors(&self, model: &GgufModel) -> Result<()> {
        for (name, dims) in self.tensor_shapes() {
            let msg = match model.tensor(&name) {
                None => "missing".to_string(),
                Some(t) if trimmed(&t.dims) != trimmed(&dims) => {
                    format!("shape {:?}, expected {dims:?}", t.dims)
                }
                Some(_) => continue,
            };
            return Err(ConfigError::Tensor { name, msg });
        }
        Ok(())
    }
}

/// llama.cpp's quantizer stores every tensor with four dimensions: drop the trailing ones.
fn trimmed(dims: &[u64]) -> &[u64] {
    let n = dims.iter().rposition(|&d| d != 1).map_or(0, |p| p + 1);
    &dims[..n]
}

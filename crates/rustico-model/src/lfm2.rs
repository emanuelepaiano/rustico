//! GGUF configuration for Liquid AI `lfm2` and `lfm2moe` (LFM2 / LFM2.5) hybrid models.
//!
//! Each layer is either a causal gated `ShortConv` block (`n_head_kv[il] == 0`) or a GQA
//! attention block with per-head QK-norm and NeoX RoPE, followed by either a dense SwiGLU FFN
//! or a routed MoE FFN (`lfm2moe`).

use rustico_gguf::{GgufHeader, GgufModel, Value};

use crate::config::ConfigError;

/// Router activation function for `lfm2moe` (`{arch}.expert_gating_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lfm2Gating {
    Softmax,
    Sigmoid,
}

#[derive(Clone, Debug)]
pub struct Lfm2Config {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    /// Per-layer KV head count (`0` means ShortConv layer).
    pub n_head_kv: Vec<usize>,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub shortconv_l_cache: usize,
    pub sliding_window: Option<usize>,
    pub n_layer_dense_lead: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub expert_gating: Lfm2Gating,
    pub expert_weights_scale: f32,
    pub tied_output: bool,
    /// Name of the final RMS norm tensor (`token_embd_norm.weight` in llama.cpp LFM2 GGUFs,
    /// falling back to `output_norm.weight`).
    pub output_norm_name: String,
}

impl Lfm2Config {
    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h.architecture().unwrap_or("");
        if arch != "lfm2" && arch != "lfm2moe" {
            return Err(ConfigError::UnsupportedArch(arch.to_owned()));
        }
        let u = |s: &str| -> Result<usize, ConfigError> {
            let k = format!("{arch}.{s}");
            h.get_u64(&k)
                .map(|v| v as usize)
                .ok_or(ConfigError::Missing(k))
        };
        let f = |s: &str| -> Result<f32, ConfigError> {
            let k = format!("{arch}.{s}");
            h.get_f64(&k)
                .map(|v| v as f32)
                .ok_or(ConfigError::Missing(k))
        };

        let n_layer = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_ff = u("feed_forward_length")?;
        let n_head = u("attention.head_count")?;
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head.max(1));
        let n_ctx_train = u("context_length").unwrap_or(32768);
        let rms_eps = f("attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = f("rope.freq_base").unwrap_or(1_000_000.0);
        let shortconv_l_cache = u("shortconv.l_cache")?;
        if shortconv_l_cache < 2 {
            return Err(ConfigError::Invalid {
                key: format!("{arch}.shortconv.l_cache"),
                msg: format!("expected >= 2, got {shortconv_l_cache}"),
            });
        }

        let kv_key = format!("{arch}.attention.head_count_kv");
        let n_head_kv = read_u32_or_arr(h, &kv_key, n_layer)?;

        let sliding_window = u("attention.sliding_window").ok().filter(|&v| v > 0);

        let is_moe = arch == "lfm2moe";
        let n_layer_dense_lead = if is_moe {
            u("leading_dense_block_count").unwrap_or(0)
        } else {
            n_layer
        };
        let n_expert = if is_moe { u("expert_count")? } else { 0 };
        let n_expert_used = if is_moe { u("expert_used_count")? } else { 0 };
        let n_ff_exp = if is_moe {
            let k = format!("{arch}.expert_feed_forward_length");
            read_u32_or_arr(h, &k, n_layer)?
                .into_iter()
                .find(|&v| v > 0)
                .unwrap_or(n_ff)
        } else {
            0
        };
        let expert_gating = match h.get_u64(&format!("{arch}.expert_gating_func")) {
            Some(2) => Lfm2Gating::Sigmoid,
            _ => Lfm2Gating::Softmax,
        };
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(1.0);

        let n_vocab = h
            .get_u64(&format!("{arch}.vocab_size"))
            .map(|v| v as usize)
            .or_else(|| {
                h.get("tokenizer.ggml.tokens")
                    .and_then(Value::as_array)
                    .map(|(_, a)| a.len())
            })
            .or_else(|| h.tensor("token_embd.weight").map(|t| t.dims[1] as usize))
            .ok_or_else(|| ConfigError::Missing(format!("{arch}.vocab_size")))?;

        let tied_output = h.tensor("output.weight").is_none();
        let output_norm_name = if h.tensor("token_embd_norm.weight").is_some() {
            "token_embd_norm.weight".to_owned()
        } else {
            "output_norm.weight".to_owned()
        };

        Ok(Self {
            arch: arch.to_owned(),
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            n_ctx_train,
            rms_eps,
            rope_freq_base,
            shortconv_l_cache,
            sliding_window,
            n_layer_dense_lead,
            n_expert,
            n_expert_used,
            n_ff_exp,
            expert_gating,
            expert_weights_scale,
            tied_output,
            output_norm_name,
        })
    }

    pub fn is_shortconv(&self, layer: usize) -> bool {
        self.n_head_kv[layer] == 0
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.n_expert > 0 && layer >= self.n_layer_dense_lead
    }

    pub fn validate_tensors(&self, m: &GgufModel) -> Result<(), ConfigError> {
        let h = m.header();
        let req = |name: &str| -> Result<(), ConfigError> {
            h.tensor(name)
                .map(|_| ())
                .ok_or_else(|| ConfigError::Missing(name.to_owned()))
        };
        req("token_embd.weight")?;
        req(&self.output_norm_name)?;
        if !self.tied_output {
            req("output.weight")?;
        }
        for i in 0..self.n_layer {
            req(&format!("blk.{i}.attn_norm.weight"))?;
            req(&format!("blk.{i}.ffn_norm.weight"))?;
            if self.is_shortconv(i) {
                req(&format!("blk.{i}.shortconv.conv.weight"))?;
                req(&format!("blk.{i}.shortconv.in_proj.weight"))?;
                req(&format!("blk.{i}.shortconv.out_proj.weight"))?;
            } else {
                req(&format!("blk.{i}.attn_q_norm.weight"))?;
                req(&format!("blk.{i}.attn_k_norm.weight"))?;
                req(&format!("blk.{i}.attn_q.weight"))?;
                req(&format!("blk.{i}.attn_k.weight"))?;
                req(&format!("blk.{i}.attn_v.weight"))?;
                req(&format!("blk.{i}.attn_output.weight"))?;
            }
            if self.is_moe_layer(i) {
                req(&format!("blk.{i}.ffn_gate_inp.weight"))?;
                req(&format!("blk.{i}.ffn_gate_exps.weight"))?;
                req(&format!("blk.{i}.ffn_up_exps.weight"))?;
                req(&format!("blk.{i}.ffn_down_exps.weight"))?;
            } else {
                req(&format!("blk.{i}.ffn_gate.weight"))?;
                req(&format!("blk.{i}.ffn_up.weight"))?;
                req(&format!("blk.{i}.ffn_down.weight"))?;
            }
        }
        Ok(())
    }
}

fn read_u32_or_arr(h: &GgufHeader, key: &str, len: usize) -> Result<Vec<usize>, ConfigError> {
    if let Some(v) = h.get_u64(key) {
        return Ok(vec![v as usize; len]);
    }
    if let Some((_, arr)) = h.get(key).and_then(Value::as_array) {
        if arr.len() < len {
            return Err(ConfigError::Invalid {
                key: key.to_owned(),
                msg: format!("array len {} < {len}", arr.len()),
            });
        }
        let mut out = Vec::with_capacity(len);
        for v in arr.iter().take(len) {
            let n = v.as_u64().ok_or_else(|| ConfigError::Invalid {
                key: key.to_owned(),
                msg: "expected integer array".into(),
            })?;
            out.push(n as usize);
        }
        return Ok(out);
    }
    Err(ConfigError::Missing(key.to_owned()))
}

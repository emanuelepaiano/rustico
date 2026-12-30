//! GGUF configuration for `qwen35moe` (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, 122B-A10B, 397B-A17B).
//!
//! Reference: `llama.cpp/src/models/qwen35moe.cpp`.

use rustico_gguf::{GgufHeader, GgufModel, Value};

use crate::config::ConfigError;

#[derive(Clone, Debug)]
pub struct Qwen35MoeConfig {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dims: usize,
    pub mrope_sections: Option<[usize; 3]>,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    /// Per-layer recurrent flag (`true` = Gated DeltaNet, `false` = gated GQA).
    pub is_recr: Vec<bool>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub tied_output: bool,
}

impl Qwen35MoeConfig {
    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h.architecture().unwrap_or("");
        if arch != "qwen35moe" {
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
        let n_head = u("attention.head_count")?;
        let n_head_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head.max(1));
        let n_ctx_train = u("context_length").unwrap_or(262144);
        let rms_eps = f("attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = f("rope.freq_base").unwrap_or(10_000_000.0);
        let rope_dims = u("rope.dimension_count").unwrap_or(head_dim);

        let ssm_d_conv = u("ssm.conv_kernel")?;
        let ssm_d_inner = u("ssm.inner_size")?;
        let ssm_d_state = u("ssm.state_size")?;
        let ssm_dt_rank = u("ssm.time_step_rank")?;
        let ssm_n_group = u("ssm.group_count")?;

        let is_recr = if let Some((_, arr)) = h
            .get(&format!("{arch}.attention.recurrent_layers"))
            .and_then(Value::as_array)
        {
            (0..n_layer)
                .map(|i| {
                    arr.get(i)
                        .map(|v| match v {
                            Value::Bool(b) => *b,
                            _ => v.as_u64().unwrap_or(0) != 0,
                        })
                        .unwrap_or(false)
                })
                .collect()
        } else {
            let interval = u("full_attention_interval").unwrap_or(4).max(1);
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        };

        let n_expert = u("expert_count")?;
        let n_expert_used = u("expert_used_count")?;
        let n_ff_exp = u("expert_feed_forward_length").or_else(|_| {
            h.get(&format!("{arch}.expert_feed_forward_length"))
                .and_then(Value::as_array)
                .and_then(|(_, a)| a.first().and_then(Value::as_u64))
                .map(|v| v as usize)
                .ok_or_else(|| ConfigError::Missing(format!("{arch}.expert_feed_forward_length")))
        })?;
        let n_ff_shexp = u("expert_shared_feed_forward_length").unwrap_or(n_ff_exp);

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

        let mrope_sections = h
            .get(&format!("{arch}.rope.dimension_sections"))
            .and_then(|v| v.as_array())
            .and_then(|(_, a)| {
                if a.len() >= 3 {
                    Some([
                        a[0].as_u64()? as usize,
                        a[1].as_u64()? as usize,
                        a[2].as_u64()? as usize,
                    ])
                } else {
                    None
                }
            });
        Ok(Self {
            arch: arch.to_owned(),
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            n_ctx_train,
            rms_eps,
            rope_freq_base,
            rope_dims,
            mrope_sections,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_dt_rank,
            ssm_n_group,
            is_recr,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            tied_output,
        })
    }

    pub fn validate_tensors(&self, m: &GgufModel) -> Result<(), ConfigError> {
        let h = m.header();
        let req = |name: &str| -> Result<(), ConfigError> {
            h.tensor(name)
                .map(|_| ())
                .ok_or_else(|| ConfigError::Missing(name.to_owned()))
        };
        req("token_embd.weight")?;
        req("output_norm.weight")?;
        if !self.tied_output {
            req("output.weight")?;
        }
        for (i, &is_recr) in self.is_recr.iter().enumerate().take(self.n_layer) {
            req(&format!("blk.{i}.attn_norm.weight"))?;
            req(&format!("blk.{i}.post_attention_norm.weight"))?;
            if is_recr {
                req(&format!("blk.{i}.attn_qkv.weight"))?;
                req(&format!("blk.{i}.attn_gate.weight"))?;
                req(&format!("blk.{i}.ssm_conv1d.weight"))?;
                req(&format!("blk.{i}.ssm_dt.bias"))?;
                req(&format!("blk.{i}.ssm_a"))?;
                req(&format!("blk.{i}.ssm_beta.weight"))?;
                req(&format!("blk.{i}.ssm_alpha.weight"))?;
                req(&format!("blk.{i}.ssm_norm.weight"))?;
                req(&format!("blk.{i}.ssm_out.weight"))?;
            } else {
                req(&format!("blk.{i}.attn_q.weight"))?;
                req(&format!("blk.{i}.attn_k.weight"))?;
                req(&format!("blk.{i}.attn_v.weight"))?;
                req(&format!("blk.{i}.attn_output.weight"))?;
                req(&format!("blk.{i}.attn_q_norm.weight"))?;
                req(&format!("blk.{i}.attn_k_norm.weight"))?;
            }
            req(&format!("blk.{i}.ffn_gate_inp.weight"))?;
            req(&format!("blk.{i}.ffn_down_exps.weight"))?;
            let has_split = h.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
                && h.tensor(&format!("blk.{i}.ffn_up_exps.weight")).is_some();
            let has_fused = h
                .tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                .is_some();
            if !has_split && !has_fused {
                return Err(ConfigError::Missing(format!(
                    "blk.{i}.ffn_gate_exps.weight or blk.{i}.ffn_gate_up_exps.weight"
                )));
            }
            req(&format!("blk.{i}.ffn_gate_inp_shexp.weight"))?;
            req(&format!("blk.{i}.ffn_gate_shexp.weight"))?;
            req(&format!("blk.{i}.ffn_up_shexp.weight"))?;
            req(&format!("blk.{i}.ffn_down_shexp.weight"))?;
        }
        Ok(())
    }
}

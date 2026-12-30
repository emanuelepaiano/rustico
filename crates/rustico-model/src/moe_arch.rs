//! Configuration and tensor validation for general MoE GGUF architectures (M20 P4.1–P4.3):
//! - `qwen3moe` / `qwen3next` (GQA + QK-norm + NeoX RoPE + softmax top-k MoE)
//! - `mixtral` / `gpt-oss` (GQA + NORM RoPE + optional sliding window + softmax top-k MoE)
//! - `deepseek2` (MLA compressed latent KV + decoupled RoPE + sigmoid group-limited MoE + shared)
//!
//! Every hyper-parameter is read from GGUF metadata (AGENTS.md §2.4).

use rustico_gguf::{GgufHeader, GgufModel};

use crate::{Arch, ConfigError};

/// Attention mechanism of a general MoE model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    /// Standard GQA (`qwen3moe`, `mixtral`, `gpt-oss`).
    Gqa {
        n_head_kv: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        has_qk_norm: bool,
    },
    /// Multi-Head Latent Attention (`deepseek2`): caches only `kv_lora_rank + qk_rope_head_dim`.
    Mla {
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
    },
}

/// MoE router scoring & selection policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RouterKind {
    /// Softmax over all experts, take top-k, optionally renormalize (`qwen3moe`, `mixtral`).
    Softmax { norm_topk_prob: bool },
    /// Sigmoid + optional `exp_probs_b` bias, group-limited top-k, normalized × `scale` (`deepseek2`).
    Sigmoid {
        n_group: usize,
        topk_group: usize,
        scale: f32,
    },
}

/// Hyperparameters of a general MoE model (`qwen3moe`, `deepseek2`, `mixtral`, `gpt-oss`).
#[derive(Clone, Debug)]
pub struct GeneralMoeConfig {
    pub arch: Arch,
    pub arch_prefix: String,
    pub name: Option<String>,
    pub n_layer: usize,
    pub n_leading_dense: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff_dense: usize,
    pub n_ff_expert: usize,
    pub n_ff_shared: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dims: usize,
    pub mrope_sections: Option<[usize; 3]>,
    pub rope_neox: bool,
    pub attention: AttentionKind,
    pub router: RouterKind,
    pub tied_output: bool,
}

impl GeneralMoeConfig {
    pub fn is_supported_arch(arch: &str) -> bool {
        Arch::parse(arch).is_some_and(Arch::is_general_moe)
    }

    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let prefix = h
            .architecture()
            .ok_or_else(|| ConfigError::Missing("general.architecture".into()))?;
        let arch =
            Arch::parse(prefix).ok_or_else(|| ConfigError::UnsupportedArch(prefix.to_owned()))?;
        if !arch.is_general_moe() {
            return Err(ConfigError::UnsupportedArch(prefix.to_owned()));
        }
        let u = |suffix: &str| -> Result<usize, ConfigError> {
            let k = format!("{prefix}.{suffix}");
            h.get_u64(&k)
                .map(|v| v as usize)
                .ok_or(ConfigError::Missing(k))
        };
        let u_opt = |suffix: &str, default: usize| -> usize {
            h.get_u64(&format!("{prefix}.{suffix}"))
                .map_or(default, |v| v as usize)
        };
        let f_opt = |suffix: &str, default: f32| -> f32 {
            h.get_f64(&format!("{prefix}.{suffix}"))
                .map_or(default, |v| v as f32)
        };

        let n_layer = u("block_count")?;
        let n_ctx = u("context_length")?;
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let n_expert = u("expert_count")?;
        let n_expert_used = u("expert_used_count")?;
        let n_leading_dense = u_opt("leading_dense_block_count", 0);
        let n_ff_dense = u_opt("feed_forward_length", 0);
        let n_ff_expert = u_opt("expert_feed_forward_length", n_ff_dense);
        let n_ff_shared = u_opt("expert_shared_feed_forward_length", 0);
        let embd = h
            .tensor("token_embd.weight")
            .ok_or_else(|| ConfigError::Tensor {
                name: "token_embd.weight".into(),
                msg: "missing".into(),
            })?;
        let n_vocab = embd
            .dims
            .get(1)
            .copied()
            .ok_or_else(|| ConfigError::Tensor {
                name: "token_embd.weight".into(),
                msg: format!("expected 2D shape, got {:?}", embd.dims),
            })? as usize;

        let (attention, rope_dims, rope_neox, router) = match arch {
            Arch::DeepSeek2 => {
                let q_lora_rank = u_opt("attention.q_lora_rank", 0);
                let kv_lora_rank = u("attention.kv_lora_rank")?;
                let qk_rope_head_dim = u("rope.dimension_count")?;
                let key_len = u("attention.key_length")?;
                let qk_nope_head_dim = key_len.saturating_sub(qk_rope_head_dim);
                let v_head_dim = u_opt("attention.value_length", key_len);
                let n_group = u_opt("expert_group_count", 1).max(1);
                let topk_group = u_opt("expert_group_used_count", n_group).clamp(1, n_group);
                let scale = f_opt("expert_weights_scale", 1.0);
                let scoring = u_opt("expert_gating_func", 2); // 1=softmax, 2=sigmoid
                let router = if scoring == 1 {
                    RouterKind::Softmax {
                        norm_topk_prob: true,
                    }
                } else {
                    RouterKind::Sigmoid {
                        n_group,
                        topk_group,
                        scale,
                    }
                };
                (
                    AttentionKind::Mla {
                        q_lora_rank,
                        kv_lora_rank,
                        qk_nope_head_dim,
                        qk_rope_head_dim,
                        v_head_dim,
                    },
                    qk_rope_head_dim,
                    false,
                    router,
                )
            }
            Arch::Qwen3Moe => {
                let n_head_kv = u_opt("attention.head_count_kv", n_head);
                let head_dim = u_opt("attention.key_length", n_embd / n_head.max(1));
                let rope_dims = u_opt("rope.dimension_count", head_dim);
                let norm_topk_prob = h
                    .get_bool(&format!("{prefix}.expert_weights_norm"))
                    .unwrap_or(true);
                (
                    AttentionKind::Gqa {
                        n_head_kv,
                        head_dim,
                        sliding_window: None,
                        has_qk_norm: h.tensor("blk.0.attn_q_norm.weight").is_some(),
                    },
                    rope_dims,
                    true,
                    RouterKind::Softmax { norm_topk_prob },
                )
            }
            Arch::Mixtral => {
                let n_head_kv = u_opt("attention.head_count_kv", n_head);
                let head_dim = u_opt("attention.key_length", n_embd / n_head.max(1));
                let rope_dims = u_opt("rope.dimension_count", head_dim);
                let sw = h
                    .get_u64(&format!("{prefix}.attention.sliding_window"))
                    .map(|v| v as usize)
                    .filter(|&v| v > 0);
                (
                    AttentionKind::Gqa {
                        n_head_kv,
                        head_dim,
                        sliding_window: sw,
                        has_qk_norm: false,
                    },
                    rope_dims,
                    false,
                    RouterKind::Softmax {
                        norm_topk_prob: true,
                    },
                )
            }
            _ => unreachable!(),
        };

        let mrope_sections = h
            .get(&format!("{prefix}.rope.dimension_sections"))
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
            arch,
            arch_prefix: prefix.to_owned(),
            name: h.get_str("general.name").map(str::to_owned),
            n_layer,
            n_leading_dense,
            n_ctx,
            n_embd,
            n_ff_dense,
            n_ff_expert,
            n_ff_shared,
            n_expert,
            n_expert_used,
            n_head,
            n_vocab,
            rms_eps: f_opt("attention.layer_norm_rms_epsilon", 1e-5),
            rope_freq_base: f_opt("rope.freq_base", 10_000.0),
            rope_dims,
            mrope_sections,
            rope_neox,
            attention,
            router,
            tied_output: h.tensor("output.weight").is_none(),
        })
    }

    pub fn validate_tensors(&self, m: &GgufModel) -> Result<(), ConfigError> {
        let req = |name: &str| -> Result<(), ConfigError> {
            if m.tensor(name).is_none() {
                return Err(ConfigError::Tensor {
                    name: name.to_owned(),
                    msg: "missing".into(),
                });
            }
            Ok(())
        };
        req("token_embd.weight")?;
        req("output_norm.weight")?;
        if !self.tied_output {
            req("output.weight")?;
        }
        for il in 0..self.n_layer {
            req(&format!("blk.{il}.attn_norm.weight"))?;
            req(&format!("blk.{il}.attn_output.weight"))?;
            req(&format!("blk.{il}.ffn_norm.weight"))?;
            if il < self.n_leading_dense {
                req(&format!("blk.{il}.ffn_gate.weight"))?;
                req(&format!("blk.{il}.ffn_up.weight"))?;
                req(&format!("blk.{il}.ffn_down.weight"))?;
            } else {
                req(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                req(&format!("blk.{il}.ffn_gate_exps.weight"))?;
                req(&format!("blk.{il}.ffn_up_exps.weight"))?;
                req(&format!("blk.{il}.ffn_down_exps.weight"))?;
            }
        }
        Ok(())
    }
}

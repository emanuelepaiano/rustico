//! Configuration and tensor validation for dense GGUF models (`minicpm`, `llama`, `qwen2`,
//! `qwen3`), covering MiniCPM4, Llama 2/3, Qwen2/2.5, and Qwen3 (M20 P4.4).
//! Everything is read from GGUF metadata (AGENTS.md §2.4).

use rustico_gguf::{GgufHeader, GgufModel};

use crate::ConfigError;

/// Hyperparameters of a dense Transformer model (`minicpm`, `llama`, `qwen2`, `qwen3`).
#[derive(Clone, Debug)]
pub struct MiniCpmConfig {
    pub arch: String,
    pub name: Option<String>,
    pub n_layer: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub embedding_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub rope_freq_base: f32,
    pub rope_dims: usize,
    pub mrope_sections: Option<[usize; 3]>,
    pub rope_orig_ctx: usize,
    /// `true` for NeoX half-split RoPE (`qwen2`, `qwen3`), `false` for NORM adjacent-pair RoPE (`minicpm`, `llama`).
    pub rope_neox: bool,
    /// `true` when Q/K/V projections have additive biases (`qwen2`).
    pub has_qkv_bias: bool,
    /// `true` when Q and K have per-head RMSNorm (`qwen3`).
    pub has_qk_norm: bool,
    pub tied_output: bool,
    pub has_rope_factors_short: bool,
    pub has_rope_factors_long: bool,
}

impl MiniCpmConfig {
    pub fn is_supported_arch(arch: &str) -> bool {
        matches!(arch, "minicpm" | "llama" | "qwen2" | "qwen3")
    }

    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h
            .architecture()
            .ok_or_else(|| ConfigError::Missing("general.architecture".into()))?;
        if !Self::is_supported_arch(arch) {
            return Err(ConfigError::UnsupportedArch(arch.to_owned()));
        }
        let u = |suffix: &str| -> Result<usize, ConfigError> {
            let k = format!("{arch}.{suffix}");
            h.get_u64(&k)
                .map(|v| v as usize)
                .ok_or(ConfigError::Missing(k))
        };
        let f_opt = |suffix: &str, default: f32| -> f32 {
            h.get_f64(&format!("{arch}.{suffix}"))
                .map_or(default, |v| v as f32)
        };
        let n_layer = u("block_count")?;
        let n_ctx = u("context_length")?;
        let n_embd = u("embedding_length")?;
        let n_ff = u("feed_forward_length")?;
        let n_head = u("attention.head_count")?;
        let n_head_kv = h
            .get_u64(&format!("{arch}.attention.head_count_kv"))
            .map_or(n_head, |v| v as usize);
        let head_dim = h
            .get_u64(&format!("{arch}.attention.key_length"))
            .map_or(n_embd / n_head.max(1), |v| v as usize);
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
        let rope_dims = h
            .get_u64(&format!("{arch}.rope.dimension_count"))
            .map_or(head_dim, |v| v as usize);
        let rope_orig_ctx = h
            .get_u64(&format!("{arch}.rope.scaling.original_context_length"))
            .map_or(n_ctx, |v| v as usize);
        let logit_scale = f_opt("logit_scale", 1.0);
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
            name: h.get_str("general.name").map(str::to_owned),
            n_layer,
            n_ctx,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            rms_eps: f_opt("attention.layer_norm_rms_epsilon", 1e-5),
            embedding_scale: f_opt("embedding_scale", 1.0),
            residual_scale: f_opt("residual_scale", 1.0),
            logit_scale: if logit_scale == 0.0 { 1.0 } else { logit_scale },
            rope_freq_base: f_opt("rope.freq_base", 10_000.0),
            rope_dims,
            mrope_sections,
            rope_orig_ctx,
            rope_neox: matches!(arch, "qwen2" | "qwen3"),
            has_qkv_bias: h.tensor("blk.0.attn_q.bias").is_some(),
            has_qk_norm: h.tensor("blk.0.attn_q_norm.weight").is_some(),
            tied_output: h.tensor("output.weight").is_none(),
            has_rope_factors_short: h.tensor("rope_factors_short.weight").is_some(),
            has_rope_factors_long: h.tensor("rope_factors_long.weight").is_some(),
        })
    }

    pub fn validate_tensors(&self, m: &GgufModel) -> Result<(), ConfigError> {
        let check = |name: &str, want: &[usize]| -> Result<(), ConfigError> {
            let t = m.tensor(name).ok_or_else(|| ConfigError::Tensor {
                name: name.to_owned(),
                msg: "missing".into(),
            })?;
            let want_u64: Vec<u64> = want.iter().map(|&d| d as u64).collect();
            if t.dims != want_u64 {
                return Err(ConfigError::Tensor {
                    name: name.to_owned(),
                    msg: format!("expected {:?}, got {:?}", want_u64, t.dims),
                });
            }
            Ok(())
        };
        let (e, ff, q, kv) = (
            self.n_embd,
            self.n_ff,
            self.n_head * self.head_dim,
            self.n_head_kv * self.head_dim,
        );
        check("token_embd.weight", &[e, self.n_vocab])?;
        check("output_norm.weight", &[e])?;
        if !self.tied_output {
            check("output.weight", &[e, self.n_vocab])?;
        }
        for il in 0..self.n_layer {
            check(&format!("blk.{il}.attn_norm.weight"), &[e])?;
            check(&format!("blk.{il}.attn_q.weight"), &[e, q])?;
            check(&format!("blk.{il}.attn_k.weight"), &[e, kv])?;
            check(&format!("blk.{il}.attn_v.weight"), &[e, kv])?;
            check(&format!("blk.{il}.attn_output.weight"), &[q, e])?;
            check(&format!("blk.{il}.ffn_norm.weight"), &[e])?;
            check(&format!("blk.{il}.ffn_gate.weight"), &[e, ff])?;
            check(&format!("blk.{il}.ffn_up.weight"), &[e, ff])?;
            check(&format!("blk.{il}.ffn_down.weight"), &[ff, e])?;
        }
        Ok(())
    }
}

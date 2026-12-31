//! GGUF metadata configuration for DeepSeek-V4.1 (`general.architecture = "deepseek41"`).
//!
//! All hyperparameters are read directly from GGUF metadata (no hardcoded model dimensions).

use rustico_gguf::{GgufHeader, Value};

/// Errors when reading or validating a `deepseek41` GGUF header.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("expected architecture \"deepseek41\", got {0:?}")]
    Architecture(Option<String>),
    #[error("missing GGUF metadata key `{0}`")]
    Missing(&'static str),
    #[error("invalid GGUF metadata value for `{0}`")]
    Invalid(&'static str),
}

/// Per-Layer Embedding (Engram) configuration parsed from `deepseek41.ple.*` and
/// `deepseek41.engram.*`.
#[derive(Clone, Debug)]
pub struct PleConfig {
    /// Backbone layer indices that apply Engram (`[1, 14]` in DeepSeek-V4.1-Flash).
    pub layers: Vec<usize>,
    /// Maximum n-gram order (`4` -> 2-gram, 3-gram, 4-gram).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`8` -> `24` hash columns per Engram layer).
    pub heads_per_ngram: usize,
    /// Embedding width per hash head (`256`).
    pub head_dim: usize,
    /// Per-(engram_layer, lookback) odd multipliers (`layers.len() * ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Flat row offsets into `per_layer_token_embd.weight` (`layers.len() * n_hash_cols`).
    pub head_offsets: Vec<u64>,
    /// Prime bucket modulus per `(engram_layer, hash_col)` (`layers.len() * n_hash_cols`).
    pub head_vocab_sizes: Vec<u64>,
    /// Pad token id before `token_map` compression (`2`).
    pub pad_token_id: u32,
    /// Canonical compressed token id for every vocab token (`[n_vocab]`).
    pub token_map: Vec<i32>,
}

impl PleConfig {
    /// Number of hash columns per Engram layer: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_hash_cols(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Compressed pad token id (`token_map[pad_token_id]`).
    pub fn compressed_pad_id(&self) -> i32 {
        self.token_map
            .get(self.pad_token_id as usize)
            .copied()
            .unwrap_or(self.pad_token_id as i32)
    }
}

/// Complete hyperparameters of a `deepseek41` model.
#[derive(Clone, Debug)]
pub struct DeepSeek41Config {
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub ctx_len: usize,

    // Attention (CSA / HCA)
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,

    // RoPE + YaRN
    pub rope_freq_base: f32,
    pub compress_rope_freq_base: f32,
    pub rope_original_ctx: usize,
    pub rope_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,

    // Temporal KV compression + cross-layer KV sharing + 2-level DSA indexer
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer: Option<usize>,
    pub candidate_block_size: usize,
    pub candidate_topk_blocks: usize,

    // Hyper-Connections (mHC)
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    // MoE
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_shared_experts: usize,
    pub moe_ff: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,

    // Optional Per-Layer Embedding (Engram)
    pub ple: Option<PleConfig>,
}

fn req_u32(h: &GgufHeader, key: &'static str) -> Result<usize, ConfigError> {
    h.get_u64(key)
        .map(|v| v as usize)
        .ok_or(ConfigError::Missing(key))
}

fn req_f32(h: &GgufHeader, key: &'static str) -> Result<f32, ConfigError> {
    h.get_f64(key)
        .map(|v| v as f32)
        .ok_or(ConfigError::Missing(key))
}

fn array_values<'a>(h: &'a GgufHeader, key: &'static str) -> Result<&'a [Value], ConfigError> {
    h.get(key)
        .and_then(|v| v.as_array())
        .map(|(_, arr)| arr)
        .ok_or(ConfigError::Missing(key))
}

fn req_usize_arr(h: &GgufHeader, key: &'static str) -> Result<Vec<usize>, ConfigError> {
    array_values(h, key)?
        .iter()
        .map(|v| match *v {
            Value::U8(x) => Ok(x as usize),
            Value::U16(x) => Ok(x as usize),
            Value::U32(x) => Ok(x as usize),
            Value::U64(x) => Ok(x as usize),
            Value::I8(x) if x >= 0 => Ok(x as usize),
            Value::I16(x) if x >= 0 => Ok(x as usize),
            Value::I32(x) if x >= 0 => Ok(x as usize),
            Value::I64(x) if x >= 0 => Ok(x as usize),
            _ => Err(ConfigError::Invalid(key)),
        })
        .collect()
}

fn req_u64_arr(h: &GgufHeader, key: &'static str) -> Result<Vec<u64>, ConfigError> {
    array_values(h, key)?
        .iter()
        .map(|v| match *v {
            Value::U32(x) => Ok(x as u64),
            Value::U64(x) => Ok(x),
            Value::I32(x) if x >= 0 => Ok(x as u64),
            Value::I64(x) if x >= 0 => Ok(x as u64),
            _ => Err(ConfigError::Invalid(key)),
        })
        .collect()
}

fn req_i32_arr(h: &GgufHeader, key: &'static str) -> Result<Vec<i32>, ConfigError> {
    array_values(h, key)?
        .iter()
        .map(|v| match *v {
            Value::I32(x) => Ok(x),
            Value::I64(x) => i32::try_from(x).map_err(|_| ConfigError::Invalid(key)),
            Value::U32(x) => i32::try_from(x).map_err(|_| ConfigError::Invalid(key)),
            _ => Err(ConfigError::Invalid(key)),
        })
        .collect()
}

fn req_f32_arr(h: &GgufHeader, key: &'static str) -> Result<Vec<f32>, ConfigError> {
    array_values(h, key)?
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|x| x as f32)
                .ok_or(ConfigError::Invalid(key))
        })
        .collect()
}

impl DeepSeek41Config {
    /// Parses a `deepseek41` configuration from a GGUF header.
    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h.get_str("general.architecture");
        if arch != Some("deepseek41") {
            return Err(ConfigError::Architecture(arch.map(str::to_owned)));
        }

        let n_layer = req_u32(h, "deepseek41.block_count")?;
        let n_vocab = h
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|(_, a)| a.len())
            .or_else(|| {
                h.tensor("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|d| d as usize)
            })
            .ok_or(ConfigError::Missing("tokenizer.ggml.tokens"))?;

        let n_embd = req_u32(h, "deepseek41.embedding_length")?;
        let ctx_len = req_u32(h, "deepseek41.context_length")?;

        let n_head = req_u32(h, "deepseek41.attention.head_count")?;
        let n_head_kv = req_u32(h, "deepseek41.attention.head_count_kv")?;
        let head_dim = req_u32(h, "deepseek41.attention.key_length")?;
        let qk_rope_head_dim = req_u32(h, "deepseek41.rope.dimension_count")?;
        let q_lora_rank = req_u32(h, "deepseek41.attention.q_lora_rank")?;
        let o_lora_rank = req_u32(h, "deepseek41.attention.output_lora_rank")?;
        let o_groups = req_u32(h, "deepseek41.attention.output_group_count")?;
        let sliding_window = req_u32(h, "deepseek41.attention.sliding_window")?;
        let rms_eps = req_f32(h, "deepseek41.attention.layer_norm_rms_epsilon")?;

        let rope_freq_base = req_f32(h, "deepseek41.rope.freq_base")?;
        let compress_rope_freq_base = h
            .get_f64("deepseek41.attention.compress_rope_freq_base")
            .map_or(rope_freq_base, |v| v as f32);
        let rope_original_ctx = h
            .get_u64("deepseek41.rope.scaling.original_context_length")
            .unwrap_or(0) as usize;
        let rope_factor = h
            .get_f64("deepseek41.rope.scaling.factor")
            .map_or(1.0, |v| v as f32);
        let rope_beta_fast = h
            .get_f64("deepseek41.rope.scaling.yarn_beta_fast")
            .map_or(32.0, |v| v as f32);
        let rope_beta_slow = h
            .get_f64("deepseek41.rope.scaling.yarn_beta_slow")
            .map_or(1.0, |v| v as f32);

        let compress_ratios = req_usize_arr(h, "deepseek41.attention.compress_ratios")?;
        if compress_ratios.len() < n_layer {
            return Err(ConfigError::Invalid("deepseek41.attention.compress_ratios"));
        }
        let kv_source_layers = req_usize_arr(h, "deepseek41.attention.kv_source_layers")?;
        let index_source_layers = req_usize_arr(h, "deepseek41.attention.indexer.source_layers")?;
        let index_n_heads = req_u32(h, "deepseek41.attention.indexer.head_count")?;
        let index_head_dim = req_u32(h, "deepseek41.attention.indexer.key_length")?;
        let index_topk = req_u32(h, "deepseek41.attention.indexer.top_k")?;
        let candidate_source_layer = h
            .get("deepseek41.attention.indexer.candidate_source_layer")
            .and_then(|v| match *v {
                Value::I32(x) if x >= 0 => Some(x as usize),
                Value::I64(x) if x >= 0 => Some(x as usize),
                Value::U32(x) => Some(x as usize),
                Value::U64(x) => Some(x as usize),
                _ => None,
            });
        let candidate_block_size = h
            .get_u64("deepseek41.attention.indexer.candidate_block_size")
            .unwrap_or(8) as usize;
        let candidate_topk_blocks = h
            .get_u64("deepseek41.attention.indexer.candidate_top_k_blocks")
            .unwrap_or(2048) as usize;

        let hc_mult = h.get_u64("deepseek41.hyper_connection.count").unwrap_or(4) as usize;
        let hc_sinkhorn_iters = h
            .get_u64("deepseek41.hyper_connection.sinkhorn_iterations")
            .unwrap_or(20) as usize;
        let hc_eps = h
            .get_f64("deepseek41.hyper_connection.epsilon")
            .map_or(1e-6, |v| v as f32);

        let n_expert = req_u32(h, "deepseek41.expert_count")?;
        let n_expert_used = req_u32(h, "deepseek41.expert_used_count")?;
        let n_shared_experts = h.get_u64("deepseek41.expert_shared_count").unwrap_or(1) as usize;
        let moe_ff = req_u32(h, "deepseek41.expert_feed_forward_length")?;
        let expert_gating_func = h.get_u64("deepseek41.expert_gating_func").unwrap_or(4) as u32;
        let expert_weights_scale = h
            .get_f64("deepseek41.expert_weights_scale")
            .map_or(1.0, |v| v as f32);
        let expert_weights_norm = h.get_bool("deepseek41.expert_weights_norm").unwrap_or(true);
        let swiglu_clamp_exp = h
            .get("deepseek41.swiglu_clamp_exp")
            .map(|_| req_f32_arr(h, "deepseek41.swiglu_clamp_exp"))
            .transpose()?
            .unwrap_or_else(|| vec![0.0; n_layer]);
        let swiglu_clamp_shexp = h
            .get("deepseek41.swiglu_clamp_shexp")
            .map(|_| req_f32_arr(h, "deepseek41.swiglu_clamp_shexp"))
            .transpose()?
            .unwrap_or_else(|| vec![0.0; n_layer]);

        let ple = if h.get("deepseek41.ple.layers").is_some() {
            let layers = req_usize_arr(h, "deepseek41.ple.layers")?;
            if layers.is_empty() {
                None
            } else {
                let ngram_size = req_u32(h, "deepseek41.ple.ngram_size")?;
                let heads_per_ngram = req_u32(h, "deepseek41.ple.heads_per_ngram")?;
                let head_dim = req_u32(h, "deepseek41.embedding_length_per_layer_input")?;
                let layer_multipliers = req_u64_arr(h, "deepseek41.ple.layer_multipliers")?;
                let head_offsets = req_u64_arr(h, "deepseek41.ple.head_offsets")?;
                let head_vocab_sizes = req_u64_arr(h, "deepseek41.ple.head_vocab_sizes")?;
                let pad_token_id = h.get_u64("deepseek41.engram.pad_token_id").unwrap_or(2) as u32;
                let token_map = req_i32_arr(h, "deepseek41.engram.token_map")?;
                let n_hash_cols = ngram_size.saturating_sub(1) * heads_per_ngram;
                if layer_multipliers.len() != layers.len() * ngram_size
                    || head_offsets.len() != layers.len() * n_hash_cols
                    || head_vocab_sizes.len() != layers.len() * n_hash_cols
                {
                    return Err(ConfigError::Invalid("deepseek41.ple.head_offsets"));
                }
                Some(PleConfig {
                    layers,
                    ngram_size,
                    heads_per_ngram,
                    head_dim,
                    layer_multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    pad_token_id,
                    token_map,
                })
            }
        } else {
            None
        };

        Ok(Self {
            n_layer,
            n_vocab,
            n_embd,
            ctx_len,
            n_head,
            n_head_kv,
            head_dim,
            qk_rope_head_dim,
            q_lora_rank,
            o_lora_rank,
            o_groups,
            sliding_window,
            rms_eps,
            rope_freq_base,
            compress_rope_freq_base,
            rope_original_ctx,
            rope_factor,
            rope_beta_fast,
            rope_beta_slow,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            index_n_heads,
            index_head_dim,
            index_topk,
            candidate_source_layer,
            candidate_block_size,
            candidate_topk_blocks,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            n_expert,
            n_expert_used,
            n_shared_experts,
            moe_ff,
            expert_gating_func,
            expert_weights_scale,
            expert_weights_norm,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            ple,
        })
    }

    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.kv_source_layers.contains(&layer)
    }

    pub fn is_index_source(&self, layer: usize) -> bool {
        self.index_source_layers.contains(&layer)
    }

    pub fn ple_layer_index(&self, layer: usize) -> Option<usize> {
        self.ple
            .as_ref()
            .and_then(|p| p.layers.iter().position(|&l| l == layer))
    }
}

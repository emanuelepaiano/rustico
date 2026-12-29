//! GGUF configuration for Thinking Machines Lab `inkling2` and `inkling2_loop`.
//!
//! Reference: `llama.cpp/src/models/inkling2.cpp` and `inkling2-loop.cpp`.

use rustico_gguf::{GgufHeader, GgufModel, Value};

use crate::config::ConfigError;

#[derive(Clone, Debug)]
pub struct Inkling2Config {
    pub arch: String,
    pub is_loop: bool,
    pub legacy_loop: bool,
    /// Number of physical weight layers in the GGUF.
    pub n_phys: usize,
    /// Number of cache slots (`n_phys + (n_passes - 1) * (core_end - core_start)`).
    pub n_slots: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
    pub n_embd: usize,
    pub n_head: Vec<usize>,
    pub n_head_kv: Vec<usize>,
    pub head_dim: usize,
    pub n_vocab_padded: usize,
    pub n_vocab_unpadded: usize,
    pub n_ctx_train: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub attn_res_block_size: usize,
    pub shortconv_l_cache: usize,
    pub n_relative: usize,
    pub n_relative_extent: usize,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
    pub n_expert: usize,
    pub n_expert_used: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub final_logit_softcapping: f32,
}

impl Inkling2Config {
    pub fn from_header(h: &GgufHeader) -> Result<Self, ConfigError> {
        let arch = h.architecture().unwrap_or("");
        if arch != "inkling2" && arch != "inkling2_loop" {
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

        let n_layer_raw = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_ctx_train = u("context_length").unwrap_or(32768);
        let rms_eps = f("attention.layer_norm_rms_epsilon")?;
        let qk_clip = f("attention.qk_clip")?;
        let attn_res_block_size = u("attn_res.block_size")?;
        let shortconv_l_cache = u("shortconv.l_cache")?;
        let n_relative = u("attention.relative_length")?;
        let n_relative_extent = u("attention.relative_extent")?;
        let relative_clip = f("attention.relative_clip")?;
        let log_scale_floor = u("attention.log_scale_floor")?;
        let log_scale_alpha = f("attention.log_scale_alpha")?;
        let n_vocab_padded = u("vocab_size")?;
        let n_vocab_unpadded = u("vocab_size_unpadded").unwrap_or(n_vocab_padded);
        let n_swa = u("attention.sliding_window")?;
        let n_expert = u("expert_count")?;
        let situ_beta = f("activation.situ_beta")?;
        let situ_linear_beta = f("activation.situ_linear_beta")?;
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(1.0);
        let final_logit_softcapping = f("final_logit_softcapping").unwrap_or(0.0);

        let mut n_head = read_u32_or_arr(h, &format!("{arch}.attention.head_count"), n_layer_raw)?;
        let mut n_head_kv =
            read_u32_or_arr(h, &format!("{arch}.attention.head_count_kv"), n_layer_raw)?;
        let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head[0].max(1));
        let mut n_expert_used =
            read_u32_or_arr(h, &format!("{arch}.expert_used_count"), n_layer_raw)?;
        let mut n_ff_exp = read_u32_or_arr(
            h,
            &format!("{arch}.expert_feed_forward_length"),
            n_layer_raw,
        )?;
        let mut is_swa = read_bool_arr(
            h,
            &format!("{arch}.attention.sliding_window_pattern"),
            n_layer_raw,
        )?;

        let has_legacy_loop = arch == "inkling2" && h.get_u64("inkling2.num_loops").is_some();
        let is_loop = arch == "inkling2_loop" || has_legacy_loop;
        let (n_phys, core_start, core_end, n_passes, gate_rank) = if arch == "inkling2_loop" {
            let cs = u("loop.start")?;
            let ce = u("loop.end")?;
            let np = u("loop.count")?;
            let gr = u("loop.gate_rank")?;
            (n_layer_raw, cs, ce, np, gr)
        } else if has_legacy_loop {
            let cs = u("loop.core_start")?;
            let ce = u("loop.core_end")?;
            let np = u("num_loops")?;
            let gr = u("loop.gate_rank")?;
            let n_core = ce.saturating_sub(cs);
            let n_extra = np.saturating_sub(1) * n_core;
            let phys = n_layer_raw.saturating_sub(n_extra);
            // Fold coda parameters back to physical indices (matches llama.cpp load_legacy_hparams).
            for v in (ce + n_extra)..n_layer_raw {
                let p = v - n_extra;
                n_head[p] = n_head[v];
                n_head_kv[p] = n_head_kv[v];
                n_expert_used[p] = n_expert_used[v];
                n_ff_exp[p] = n_ff_exp[v];
                is_swa[p] = is_swa[v];
            }
            n_head.truncate(phys);
            n_head_kv.truncate(phys);
            n_expert_used.truncate(phys);
            n_ff_exp.truncate(phys);
            is_swa.truncate(phys);
            (phys, cs, ce, np, gr)
        } else {
            (n_layer_raw, 0, 0, 1, 0)
        };

        let n_slots = if is_loop {
            n_phys + n_passes.saturating_sub(1) * core_end.saturating_sub(core_start)
        } else {
            n_phys
        };

        Ok(Self {
            arch: arch.to_owned(),
            is_loop,
            legacy_loop: has_legacy_loop,
            n_phys,
            n_slots,
            core_start,
            core_end,
            n_passes,
            gate_rank,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab_padded,
            n_vocab_unpadded,
            n_ctx_train,
            rms_eps,
            qk_clip,
            attn_res_block_size,
            shortconv_l_cache,
            n_relative,
            n_relative_extent,
            relative_clip,
            log_scale_floor,
            log_scale_alpha,
            n_swa,
            is_swa,
            n_expert,
            n_expert_used,
            n_ff_exp,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            final_logit_softcapping,
        })
    }

    /// Maps a cache slot index `[0..n_slots)` to its physical weight layer `[0..n_phys)`.
    pub fn layer_phys(&self, slot: usize) -> usize {
        if slot < self.n_phys {
            slot
        } else {
            self.core_start + (slot - self.n_phys) % (self.core_end - self.core_start)
        }
    }

    pub fn validate_tensors(&self, m: &GgufModel) -> Result<(), ConfigError> {
        let h = m.header();
        let req = |name: &str| -> Result<(), ConfigError> {
            h.tensor(name)
                .map(|_| ())
                .ok_or_else(|| ConfigError::Missing(name.to_owned()))
        };
        req("token_embd.weight")?;
        req("token_embd_norm.weight")?;
        req("output.weight")?;
        req("output_norm.weight")?;
        req("output_res_query.weight")?;
        for (i, &is_swa) in self.is_swa.iter().enumerate().take(self.n_phys) {
            req(&format!("blk.{i}.attn_q.weight"))?;
            req(&format!("blk.{i}.attn_k.weight"))?;
            req(&format!("blk.{i}.attn_v.weight"))?;
            req(&format!("blk.{i}.attn_output.weight"))?;
            req(&format!("blk.{i}.attn_gate.weight"))?;
            req(&format!("blk.{i}.attn_q_clip.weight"))?;
            req(&format!("blk.{i}.attn_sink_proj.weight"))?;
            req(&format!("blk.{i}.attn_rel.weight"))?;
            req(&format!("blk.{i}.attn_rel_bias.weight"))?;
            req(&format!("blk.{i}.attn_rel_clip.weight"))?;
            req(&format!("blk.{i}.attn_k_conv.weight"))?;
            req(&format!("blk.{i}.attn_v_conv.weight"))?;
            req(&format!("blk.{i}.attn_post_conv.weight"))?;
            req(&format!("blk.{i}.ffn_post_conv.weight"))?;
            if is_swa {
                req(&format!("blk.{i}.attn_norm.weight"))?;
            } else {
                req(&format!("blk.{i}.attn_q_inp_norm.weight"))?;
                req(&format!("blk.{i}.attn_k_inp_norm.weight"))?;
                req(&format!("blk.{i}.attn_v_inp_norm.weight"))?;
                req(&format!("blk.{i}.attn_k_conv_proj.weight"))?;
                req(&format!("blk.{i}.attn_v_conv_proj.weight"))?;
            }
            if i > 0 {
                req(&format!("blk.{i}.attn_res_query.weight"))?;
            }
            req(&format!("blk.{i}.ffn_res_query.weight"))?;
            req(&format!("blk.{i}.ffn_norm.weight"))?;
            req(&format!("blk.{i}.ffn_gate_inp.weight"))?;
            req(&format!("blk.{i}.ffn_gate_up_exps.weight"))?;
            req(&format!("blk.{i}.ffn_down_exps.weight"))?;
        }
        if self.is_loop {
            if self.legacy_loop {
                req("loop_res_query.weight")?;
                req("loop_kv_res_query.weight")?;
            }
            let ctrl_names = if self.legacy_loop {
                ["attn", "k", "v", "mlp"]
            } else {
                ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"]
            };
            for il in self.core_start..self.core_end {
                if !self.legacy_loop {
                    req(&format!("blk.{il}.loop_msg_query.weight"))?;
                }
                for c in ctrl_names {
                    req(&format!("blk.{il}.loop_{c}_down.weight"))?;
                    req(&format!("blk.{il}.loop_{c}_gain.weight"))?;
                    req(&format!("blk.{il}.loop_{c}_forget.weight"))?;
                }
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
            let n = v
                .as_u64()
                .or_else(|| v.as_i64().filter(|&x| x >= 0).map(|x| x as u64))
                .ok_or_else(|| ConfigError::Invalid {
                    key: key.to_owned(),
                    msg: "expected integer array".into(),
                })?;
            out.push(n as usize);
        }
        return Ok(out);
    }
    Err(ConfigError::Missing(key.to_owned()))
}

fn read_bool_arr(h: &GgufHeader, key: &str, len: usize) -> Result<Vec<bool>, ConfigError> {
    if let Some((_, arr)) = h.get(key).and_then(Value::as_array) {
        if arr.len() < len {
            return Err(ConfigError::Invalid {
                key: key.to_owned(),
                msg: format!("array len {} < {len}", arr.len()),
            });
        }
        let mut out = Vec::with_capacity(len);
        for v in arr.iter().take(len) {
            let b = match v {
                Value::Bool(b) => *b,
                _ => v
                    .as_u64()
                    .map(|n| n != 0)
                    .ok_or_else(|| ConfigError::Invalid {
                        key: key.to_owned(),
                        msg: "expected bool/int array".into(),
                    })?,
            };
            out.push(b);
        }
        return Ok(out);
    }
    Err(ConfigError::Missing(key.to_owned()))
}

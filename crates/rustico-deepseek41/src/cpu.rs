//! CPU f32 reference implementation of `DeepSeek-V4.1` (`general.architecture = "deepseek41"`).
//!
//! Ported from the official MIT-licensed `deepseek-ai/DeepSeek-V4.1-Flash-1214` reference
//! (`inference/model.py`, `inference/engram.py`, `inference/kernel.py`).
//! Covers every architectural block:
//! - 4-stream Manifold-Constrained Hyper-Connections (`mHC`) with Sinkhorn-Knopp normalization
//! - Per-Layer Embedding (`Engram` / `--ple`) n-gram hash lookup and signed-sqrt sigmoid gate
//! - Compressed Sparse Attention (`CSA`): sliding-window ring buffer, softmax-gated temporal KV
//!   compression, cross-layer KV sharing, 2-level hierarchical DSA indexer, `attn_sink`, inverse
//!   RoPE, and grouped low-rank output projection
//! - Sparse MoE with `sqrt(softplus(x))` routing, selection bias, shared expert, and clamped SwiGLU

use rustico_cpu::reference::Matrix;
use rustico_gguf::{GgmlType, GgufModel};

use crate::config::DeepSeek41Config;
use crate::engram::{EngramError, NgramHashState, PleTable};

pub(crate) type HcMixes = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Errors during `DeepSeek41Cpu` loading or forward execution.
#[derive(Debug, thiserror::Error)]
pub enum DeepSeek41Error {
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    #[error("tensor `{name}`: {msg}")]
    Tensor { name: String, msg: String },
    #[error("invalid shape or position: {0}")]
    Shape(String),
    #[error(transparent)]
    Engram(#[from] EngramError),
}

/// Per-layer KV / compressor / indexer caches for one sequence.
#[derive(Clone)]
struct LayerCache {
    /// Sliding-window KV ring buffer: `[window_size, head_dim]`.
    window_kv: Vec<f32>,
    /// Partial temporal compression group: `[compress_ratio, head_dim]` (only for `ratio > 1`).
    comp_kv_state: Vec<f32>,
    comp_score_state: Vec<f32>,
    /// Compressed KV cache: `[max_seq / ratio, head_dim]` (only on `kv_source_layers`).
    compress_kv: Vec<f32>,
    /// Indexer key cache: `[max_seq / ratio, index_head_dim]` (only on `kv_source_layers`).
    index_k: Vec<f32>,
}

/// Sequence state for [`DeepSeek41Cpu`] and [`crate::DeepSeek41Gpu`].
#[derive(Clone)]
pub struct DeepSeek41State {
    pub pos: usize,
    ctx: usize,
    layers: Vec<LayerCache>,
    pub(crate) engram_hash: NgramHashState,
}

impl DeepSeek41State {
    pub fn new(c: &DeepSeek41Config, ctx: usize) -> Self {
        let layers = (0..c.n_layer)
            .map(|il| {
                let ratio = c.compress_ratios[il];
                let is_kv_src = c.is_kv_source(il) && ratio > 0;
                let comp_slots = if is_kv_src { ctx / ratio + 1 } else { 0 };
                LayerCache {
                    window_kv: vec![0.0; c.sliding_window * c.head_dim],
                    comp_kv_state: if is_kv_src && ratio > 1 {
                        vec![0.0; ratio * c.head_dim]
                    } else {
                        Vec::new()
                    },
                    comp_score_state: if is_kv_src && ratio > 1 {
                        vec![f32::NEG_INFINITY; ratio * c.head_dim]
                    } else {
                        Vec::new()
                    },
                    compress_kv: vec![0.0; comp_slots * c.head_dim],
                    index_k: vec![0.0; comp_slots * c.index_head_dim],
                }
            })
            .collect();
        Self {
            pos: 0,
            ctx,
            layers,
            engram_hash: NgramHashState::new(),
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.engram_hash.truncate(0);
        for l in &mut self.layers {
            l.window_kv.fill(0.0);
            l.comp_kv_state.fill(0.0);
            l.comp_score_state.fill(f32::NEG_INFINITY);
            l.compress_kv.fill(0.0);
            l.index_k.fill(0.0);
        }
    }

    pub(crate) fn update_window(
        &mut self,
        il: usize,
        kv_raw: &[f32],
        seq: usize,
        start_pos: usize,
        win: usize,
        hd: usize,
    ) -> (Vec<f32>, usize, Vec<Vec<i32>>) {
        let cache = &mut self.layers[il];
        for ti in 0..seq {
            let slot = (start_pos + ti) % win;
            cache.window_kv[slot * hd..(slot + 1) * hd]
                .copy_from_slice(&kv_raw[ti * hd..(ti + 1) * hd]);
        }
        if start_pos == 0 {
            let idxs = (0..seq)
                .map(|ti| {
                    let lo = ti.saturating_sub(win - 1);
                    (lo..=ti).map(|p| p as i32).collect()
                })
                .collect();
            (kv_raw.to_vec(), seq, idxs)
        } else if seq == 1 {
            let valid = (start_pos + 1).min(win);
            let pool = cache.window_kv[..valid * hd].to_vec();
            let idxs = vec![(0..valid).map(|p| p as i32).collect()];
            (pool, valid, idxs)
        } else {
            let pool = cache.window_kv[..win * hd].to_vec();
            let idxs = (0..seq)
                .map(|ti| {
                    let cur = start_pos + ti;
                    let lo = cur.saturating_sub(win - 1);
                    (lo..=cur).map(|p| (p % win) as i32).collect()
                })
                .collect();
            (pool, win, idxs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_compressor(
        &mut self,
        il: usize,
        kv: &[f32],
        scores: Option<&[f32]>,
        norm_w: &[f32],
        seq: usize,
        start_pos: usize,
        ratio: usize,
        hd: usize,
        rms_eps: f32,
    ) -> Option<(usize, Vec<f32>)> {
        if ratio == 1 {
            let mut out = kv.to_vec();
            rms_norm_rows(&mut out, norm_w, hd, rms_eps);
            return Some((start_pos, out));
        }
        let scores = scores.expect("compressor gate scores required when ratio > 1");
        let cache = &mut self.layers[il];
        let first_grp = start_pos / ratio;
        let mut out = Vec::new();
        for ti in 0..seq {
            let pos = start_pos + ti;
            let slot = pos % ratio;
            cache.comp_kv_state[slot * hd..(slot + 1) * hd]
                .copy_from_slice(&kv[ti * hd..(ti + 1) * hd]);
            cache.comp_score_state[slot * hd..(slot + 1) * hd]
                .copy_from_slice(&scores[ti * hd..(ti + 1) * hd]);
            if (pos + 1) % ratio == 0 {
                let mut pooled = vec![0.0f32; hd];
                for d_i in 0..hd {
                    let mut smax = f32::NEG_INFINITY;
                    for r in 0..ratio {
                        let s = cache.comp_score_state[r * hd + d_i];
                        if s > smax {
                            smax = s;
                        }
                    }
                    let mut ssum = 0.0f32;
                    for r in 0..ratio {
                        ssum += (cache.comp_score_state[r * hd + d_i] - smax).exp();
                    }
                    let mut acc = 0.0f32;
                    for r in 0..ratio {
                        let w = (cache.comp_score_state[r * hd + d_i] - smax).exp() / ssum;
                        acc += w * cache.comp_kv_state[r * hd + d_i];
                    }
                    pooled[d_i] = acc;
                }
                rms_norm_rows(&mut pooled, norm_w, hd, rms_eps);
                out.extend_from_slice(&pooled);
            }
        }
        if out.is_empty() {
            None
        } else {
            Some((first_grp, out))
        }
    }

    pub(crate) fn write_index_k(&mut self, il: usize, first_grp: usize, k: &[f32], id: usize) {
        let n_grp = k.len() / id;
        self.layers[il].index_k[first_grp * id..(first_grp + n_grp) * id].copy_from_slice(k);
    }

    pub(crate) fn index_k_slice(&self, il: usize, n_comp: usize, id: usize) -> &[f32] {
        &self.layers[il].index_k[..n_comp * id]
    }

    pub(crate) fn write_compress_kv(
        &mut self,
        il: usize,
        first_grp: usize,
        lat: &[f32],
        hd: usize,
    ) {
        let n_grp = lat.len() / hd;
        self.layers[il].compress_kv[first_grp * hd..(first_grp + n_grp) * hd].copy_from_slice(lat);
    }

    pub(crate) fn compress_kv_slice(&self, il: usize, n_comp: usize, hd: usize) -> &[f32] {
        &self.layers[il].compress_kv[..n_comp * hd]
    }
}

/// CPU reference engine for `deepseek41`.
pub struct DeepSeek41Cpu<'m, 'p> {
    pub cfg: DeepSeek41Config,
    model: &'m GgufModel,
    ple: Option<PleTable<'p>>,
    /// Precomputed `(cos, sin)` tables for pure sliding-window layers (`[ctx, rope_dim/2]`).
    rope_win: Vec<(f32, f32)>,
    /// Precomputed `(cos, sin)` tables for compressed layers with YaRN (`[ctx, rope_dim/2]`).
    rope_comp: Vec<(f32, f32)>,
    ctx: usize,
}

impl<'m, 'p> DeepSeek41Cpu<'m, 'p> {
    pub fn new(
        cfg: DeepSeek41Config,
        model: &'m GgufModel,
        ple: Option<PleTable<'p>>,
        ctx: usize,
    ) -> Result<Self, DeepSeek41Error> {
        let ctx = ctx.min(cfg.ctx_len).max(1);
        let rope_win = precompute_freqs(
            cfg.qk_rope_head_dim,
            ctx,
            0,
            cfg.rope_freq_base,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        let rope_comp = precompute_freqs(
            cfg.qk_rope_head_dim,
            ctx,
            cfg.rope_original_ctx,
            cfg.compress_rope_freq_base,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        Ok(Self {
            cfg,
            model,
            ple,
            rope_win,
            rope_comp,
            ctx,
        })
    }

    pub fn new_state(&self) -> DeepSeek41State {
        let c = &self.cfg;
        let layers = (0..c.n_layer)
            .map(|il| {
                let ratio = c.compress_ratios[il];
                let is_kv_src = c.is_kv_source(il) && ratio > 0;
                let comp_slots = if is_kv_src { self.ctx / ratio + 1 } else { 0 };
                LayerCache {
                    window_kv: vec![0.0; c.sliding_window * c.head_dim],
                    comp_kv_state: if is_kv_src && ratio > 1 {
                        vec![0.0; ratio * c.head_dim]
                    } else {
                        Vec::new()
                    },
                    comp_score_state: if is_kv_src && ratio > 1 {
                        vec![f32::NEG_INFINITY; ratio * c.head_dim]
                    } else {
                        Vec::new()
                    },
                    compress_kv: vec![0.0; comp_slots * c.head_dim],
                    index_k: vec![0.0; comp_slots * c.index_head_dim],
                }
            })
            .collect();
        DeepSeek41State {
            pos: 0,
            ctx: self.ctx,
            layers,
            engram_hash: NgramHashState::new(),
        }
    }

    fn tensor_raw(&self, name: &str) -> Result<(Vec<u64>, GgmlType, &'m [u8]), DeepSeek41Error> {
        let info = self
            .model
            .tensor(name)
            .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
        let data = self
            .model
            .tensor_data(name)
            .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
        Ok((info.dims.clone(), info.ty, data))
    }

    fn load_f32(&self, name: &str, expected: usize) -> Result<Vec<f32>, DeepSeek41Error> {
        let (dims, ty, data) = self.tensor_raw(name)?;
        let total: usize = dims.iter().map(|&d| d as usize).product();
        if total != expected {
            return Err(DeepSeek41Error::Tensor {
                name: name.to_owned(),
                msg: format!("expected {expected} elements, got {total}"),
            });
        }
        let m = Matrix::new(ty, total, 1, data).map_err(|e| DeepSeek41Error::Tensor {
            name: name.to_owned(),
            msg: e.to_string(),
        })?;
        let mut out = vec![0.0f32; total];
        m.row(0, &mut out).map_err(|e| DeepSeek41Error::Tensor {
            name: name.to_owned(),
            msg: e.to_string(),
        })?;
        Ok(out)
    }

    fn load_mat(&self, name: &str) -> Result<Matrix<'m>, DeepSeek41Error> {
        let (dims, ty, data) = self.tensor_raw(name)?;
        let cols = dims.first().copied().unwrap_or(0) as usize;
        let rows = dims.get(1).copied().unwrap_or(1) as usize;
        Matrix::new(ty, cols, rows, data).map_err(|e| DeepSeek41Error::Tensor {
            name: name.to_owned(),
            msg: e.to_string(),
        })
    }

    fn matmul_2d(&self, name: &str, x: &[f32], seq: usize) -> Result<Vec<f32>, DeepSeek41Error> {
        let m = self.load_mat(name)?;
        let in_dim = m.cols;
        let out_dim = m.rows;
        if x.len() != seq * in_dim {
            return Err(DeepSeek41Error::Tensor {
                name: name.to_owned(),
                msg: format!("input len {} != {seq} * {in_dim}", x.len()),
            });
        }
        let mut y = vec![0.0f32; seq * out_dim];
        for t in 0..seq {
            m.matvec(
                &x[t * in_dim..(t + 1) * in_dim],
                &mut y[t * out_dim..(t + 1) * out_dim],
            )
            .map_err(|e| DeepSeek41Error::Tensor {
                name: name.to_owned(),
                msg: e.to_string(),
            })?;
        }
        Ok(y)
    }

    /// Runs `tokens` starting at `st.pos`, advancing `st.pos += tokens.len()`.
    /// Returns the logits of the last token (`[n_vocab]`).
    pub fn forward(
        &self,
        st: &mut DeepSeek41State,
        tokens: &[u32],
    ) -> Result<Vec<f32>, DeepSeek41Error> {
        let seq = tokens.len();
        if seq == 0 || st.pos + seq > st.ctx {
            return Err(DeepSeek41Error::Shape(format!(
                "{seq} tokens at pos {} exceeds ctx {}",
                st.pos, st.ctx
            )));
        }
        let c = &self.cfg;
        let d = c.n_embd;
        let hc = c.hc_mult;
        let start_pos = st.pos;

        // 1. Engram n-gram hashes for this chunk (if PLE is configured).
        let engram_hashes = c
            .ple
            .as_ref()
            .map(|ple| st.engram_hash.push_and_hash(ple, tokens, start_pos, None));

        // 2. Token embeddings -> expand to `hc_mult` parallel residual streams `[seq, hc, d]`.
        let emb_mat = self.load_mat("token_embd.weight")?;
        let mut h = vec![0.0f32; seq * hc * d];
        let mut row = vec![0.0f32; d];
        for (ti, &tok) in tokens.iter().enumerate() {
            emb_mat
                .row(tok as usize, &mut row)
                .map_err(|e| DeepSeek41Error::Tensor {
                    name: "token_embd.weight".into(),
                    msg: e.to_string(),
                })?;
            for copy in 0..hc {
                h[(ti * hc + copy) * d..(ti * hc + copy + 1) * d].copy_from_slice(&row);
            }
        }

        // Initial one-hot pre_mix `[seq, hc]` = [1, 0, ..., 0].
        let mut pre_mix = vec![0.0f32; seq * hc];
        for ti in 0..seq {
            pre_mix[ti * hc] = 1.0;
        }

        // Cross-layer shared attention state (updated in layer order).
        let mut shared_kv_src: Option<usize> = None;
        let mut shared_topk: Vec<Vec<i32>> = Vec::new();
        let mut shared_candidates: Vec<Vec<bool>> = Vec::new();

        for il in 0..c.n_layer {
            // Optional Engram (PLE) gating before the block.
            if let (Some(ple_cfg), Some(ple_tbl), Some(hashes), Some(ple_li)) =
                (&c.ple, &self.ple, &engram_hashes, c.ple_layer_index(il))
            {
                self.apply_engram(il, ple_cfg, ple_tbl, hashes, ple_li, seq, &mut h)?;
            }

            // ---- Attention sublayer with mHC ----
            let (attn_pre, attn_post, attn_comb) = self.hc_mixes(
                &h,
                seq,
                &format!("blk.{il}.hc_attn_fn.weight"),
                &format!("blk.{il}.hc_attn_scale.weight"),
                &format!("blk.{il}.hc_attn_base.weight"),
            )?;
            let mut x_in = hc_pre(&h, &pre_mix, seq, hc, d);
            let attn_norm = self.load_f32(&format!("blk.{il}.attn_norm.weight"), d)?;
            rms_norm_rows(&mut x_in, &attn_norm, d, c.rms_eps);

            let attn_out = self.attention(
                il,
                &x_in,
                seq,
                start_pos,
                &mut st.layers,
                &mut shared_kv_src,
                &mut shared_topk,
                &mut shared_candidates,
            )?;
            h = hc_post(&attn_out, &h, &attn_post, &attn_comb, seq, hc, d);

            // ---- MoE FFN sublayer with mHC ----
            let (ffn_pre, ffn_post, ffn_comb) = self.hc_mixes(
                &h,
                seq,
                &format!("blk.{il}.hc_ffn_fn.weight"),
                &format!("blk.{il}.hc_ffn_scale.weight"),
                &format!("blk.{il}.hc_ffn_base.weight"),
            )?;
            let mut ffn_in = hc_pre(&h, &attn_pre, seq, hc, d);
            let ffn_norm = self.load_f32(&format!("blk.{il}.ffn_norm.weight"), d)?;
            rms_norm_rows(&mut ffn_in, &ffn_norm, d, c.rms_eps);

            let ffn_out = self.moe(il, &ffn_in, seq)?;
            h = hc_post(&ffn_out, &h, &ffn_post, &ffn_comb, seq, hc, d);
            pre_mix = ffn_pre;
        }

        // Collapse final streams with last `pre_mix`, apply `output_norm`, project last token.
        let mut collapsed = hc_pre(&h, &pre_mix, seq, hc, d);
        let last = &mut collapsed[(seq - 1) * d..seq * d];
        let out_norm = self.load_f32("output_norm.weight", d)?;
        rms_norm_rows(last, &out_norm, d, c.rms_eps);

        let out_mat = self.load_mat("output.weight")?;
        let mut logits = vec![0.0f32; c.n_vocab];
        out_mat
            .matvec(last, &mut logits)
            .map_err(|e| DeepSeek41Error::Tensor {
                name: "output.weight".into(),
                msg: e.to_string(),
            })?;

        st.pos = start_pos + seq;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_engram(
        &self,
        il: usize,
        ple_cfg: &crate::config::PleConfig,
        ple_tbl: &PleTable<'p>,
        hashes: &[u64],
        ple_li: usize,
        seq: usize,
        h: &mut [f32],
    ) -> Result<(), DeepSeek41Error> {
        let c = &self.cfg;
        let d = c.n_embd;
        let hc = c.hc_mult;
        let n_layers = ple_cfg.layers.len();
        let n_cols = ple_cfg.n_hash_cols();
        let in_dim = n_cols * ple_cfg.head_dim;

        let mut lookup_buf = vec![0.0f32; seq * in_dim];
        for ti in 0..seq {
            let h_slice =
                &hashes[(ti * n_layers + ple_li) * n_cols..(ti * n_layers + ple_li + 1) * n_cols];
            ple_tbl.lookup(h_slice, &mut lookup_buf[ti * in_dim..(ti + 1) * in_dim])?;
        }

        let kv = self.matmul_2d(&format!("blk.{il}.engram_kv.weight"), &lookup_buf, seq)?;
        let gate_w = self.load_f32(&format!("blk.{il}.engram_gate.weight"), hc * d)?;
        let kv_stride = (hc + 1) * d;
        let inv_sqrt_d = (d as f32).recip().sqrt();
        const CLAMP_VAL: f32 = 1e-6;

        for ti in 0..seq {
            let kv_t = &kv[ti * kv_stride..(ti + 1) * kv_stride];
            let val = &kv_t[hc * d..(hc + 1) * d];
            for copy in 0..hc {
                let key = &kv_t[copy * d..(copy + 1) * d];
                let gw = &gate_w[copy * d..(copy + 1) * d];
                let h_slot = &mut h[(ti * hc + copy) * d..(ti * hc + copy + 1) * d];

                let h_ms = h_slot.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                let k_ms = key.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                let rstd = (h_ms + c.rms_eps).sqrt().recip() * (k_ms + c.rms_eps).sqrt().recip();
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += h_slot[j] * gw[j] * key[j];
                }
                dot *= rstd * inv_sqrt_d;
                let s = dot.abs().max(CLAMP_VAL).sqrt().copysign(dot);
                let g = 1.0 / (1.0 + (-s).exp());
                for j in 0..d {
                    h_slot[j] += g * val[j];
                }
            }
        }
        Ok(())
    }

    fn hc_mixes(
        &self,
        h: &[f32],
        seq: usize,
        fn_name: &str,
        scale_name: &str,
        base_name: &str,
    ) -> Result<HcMixes, DeepSeek41Error> {
        let c = &self.cfg;
        let hc = c.hc_mult;
        let hc_dim = hc * c.n_embd;
        let mix_hc = (2 + hc) * hc;

        let hc_scale = self.load_f32(scale_name, 3)?;
        let hc_base = self.load_f32(base_name, mix_hc)?;
        let raw = self.matmul_2d(fn_name, h, seq)?;

        let mut pre = vec![0.0f32; seq * hc];
        let mut post = vec![0.0f32; seq * hc];
        let mut comb = vec![0.0f32; seq * hc * hc];

        for ti in 0..seq {
            let x = &h[ti * hc_dim..(ti + 1) * hc_dim];
            let ms = x.iter().map(|&v| v * v).sum::<f32>() / hc_dim as f32;
            let rsqrt = (ms + c.rms_eps).sqrt().recip();
            let m = &raw[ti * mix_hc..(ti + 1) * mix_hc];

            for j in 0..hc {
                let p = m[j] * rsqrt * hc_scale[0] + hc_base[j];
                pre[ti * hc + j] = 1.0 / (1.0 + (-p).exp()) + c.hc_eps;
            }
            for j in 0..hc {
                let p = m[hc + j] * rsqrt * hc_scale[1] + hc_base[hc + j];
                post[ti * hc + j] = 2.0 / (1.0 + (-p).exp());
            }

            let mut mat = vec![0.0f32; hc * hc];
            for j in 0..hc {
                let mut rmax = f32::NEG_INFINITY;
                for k in 0..hc {
                    let v =
                        m[2 * hc + j * hc + k] * rsqrt * hc_scale[2] + hc_base[2 * hc + j * hc + k];
                    mat[j * hc + k] = v;
                    if v > rmax {
                        rmax = v;
                    }
                }
                let mut rsum = 0.0f32;
                for k in 0..hc {
                    let e = (mat[j * hc + k] - rmax).exp();
                    mat[j * hc + k] = e;
                    rsum += e;
                }
                for k in 0..hc {
                    mat[j * hc + k] = mat[j * hc + k] / rsum + c.hc_eps;
                }
            }
            // Column normalize
            for k in 0..hc {
                let mut csum = 0.0f32;
                for j in 0..hc {
                    csum += mat[j * hc + k];
                }
                let inv = (csum + c.hc_eps).recip();
                for j in 0..hc {
                    mat[j * hc + k] *= inv;
                }
            }
            // Remaining Sinkhorn-Knopp iterations
            for _ in 0..c.hc_sinkhorn_iters.saturating_sub(1) {
                for j in 0..hc {
                    let mut rsum = 0.0f32;
                    for k in 0..hc {
                        rsum += mat[j * hc + k];
                    }
                    let inv = (rsum + c.hc_eps).recip();
                    for k in 0..hc {
                        mat[j * hc + k] *= inv;
                    }
                }
                for k in 0..hc {
                    let mut csum = 0.0f32;
                    for j in 0..hc {
                        csum += mat[j * hc + k];
                    }
                    let inv = (csum + c.hc_eps).recip();
                    for j in 0..hc {
                        mat[j * hc + k] *= inv;
                    }
                }
            }
            comb[ti * hc * hc..(ti + 1) * hc * hc].copy_from_slice(&mat);
        }
        Ok((pre, post, comb))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        il: usize,
        x: &[f32],
        seq: usize,
        start_pos: usize,
        caches: &mut [LayerCache],
        shared_kv_src: &mut Option<usize>,
        shared_topk: &mut Vec<Vec<i32>>,
        shared_candidates: &mut Vec<Vec<bool>>,
    ) -> Result<Vec<f32>, DeepSeek41Error> {
        let c = &self.cfg;
        let hd = c.head_dim;
        let rd = c.qk_rope_head_dim;
        let nh = c.n_head;
        let win = c.sliding_window;
        let ratio = c.compress_ratios[il];
        let freqs = if ratio > 0 {
            &self.rope_comp
        } else {
            &self.rope_win
        };
        let half_r = rd / 2;

        // 1. Low-rank Q: qr = q_norm(wq_a(x)), q = wq_b(qr), RoPE on last `rd` dims.
        let mut qr = self.matmul_2d(&format!("blk.{il}.attn_q_a.weight"), x, seq)?;
        let q_norm = self.load_f32(&format!("blk.{il}.attn_q_a_norm.weight"), c.q_lora_rank)?;
        rms_norm_rows(&mut qr, &q_norm, c.q_lora_rank, c.rms_eps);
        let mut q = self.matmul_2d(&format!("blk.{il}.attn_q_b.weight"), &qr, seq)?;
        for ti in 0..seq {
            let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
            for h_idx in 0..nh {
                let q_tail = &mut q[(ti * nh + h_idx) * hd + (hd - rd)..(ti * nh + h_idx + 1) * hd];
                apply_rope_adjacent(q_tail, f, false);
            }
        }

        // 2. Sliding-window raw KV: kv = kv_norm(wkv(x)), RoPE on last `rd`, write to ring buffer.
        let mut kv_raw = self.matmul_2d(&format!("blk.{il}.attn_kv.weight"), x, seq)?;
        let kv_norm = self.load_f32(&format!("blk.{il}.attn_kv_a_norm.weight"), hd)?;
        rms_norm_rows(&mut kv_raw, &kv_norm, hd, c.rms_eps);
        for ti in 0..seq {
            let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
            apply_rope_adjacent(&mut kv_raw[ti * hd + (hd - rd)..(ti + 1) * hd], f, false);
        }

        let (win_kv_slice, win_n, win_idxs): (Vec<f32>, usize, Vec<Vec<i32>>) = {
            let cache = &mut caches[il];
            for ti in 0..seq {
                let slot = (start_pos + ti) % win;
                cache.window_kv[slot * hd..(slot + 1) * hd]
                    .copy_from_slice(&kv_raw[ti * hd..(ti + 1) * hd]);
            }
            if start_pos == 0 {
                let idxs = (0..seq)
                    .map(|ti| {
                        let lo = ti.saturating_sub(win - 1);
                        (lo..=ti).map(|p| p as i32).collect()
                    })
                    .collect();
                (kv_raw, seq, idxs)
            } else {
                // Multi-token or single-token continuation: assemble the window slots for each query.
                // For decode (`seq == 1`), every valid ring slot up to `start_pos` is visible.
                let valid = (start_pos + seq).min(win);
                let mut pool = Vec::with_capacity((valid + seq) * hd);
                // Store the ring buffer slots `0..valid`, and for `seq > 1` fall back to causal slots.
                if seq == 1 {
                    pool.extend_from_slice(&cache.window_kv[..valid * hd]);
                    let idxs = vec![(0..valid).map(|p| p as i32).collect()];
                    (pool, valid, idxs)
                } else {
                    // For chunked prefill (`start_pos > 0, seq > 1`), use ring snapshot + new tokens.
                    // In practice `start_pos + ti` is written into slot `(start_pos + ti) % win`;
                    // keep `kv_raw` for the chunk plus any pre-existing ring entries.
                    pool.extend_from_slice(&cache.window_kv[..win * hd]);
                    let idxs = (0..seq)
                        .map(|ti| {
                            let cur = start_pos + ti;
                            let lo = cur.saturating_sub(win - 1);
                            (lo..=cur).map(|p| (p % win) as i32).collect()
                        })
                        .collect();
                    (pool, win, idxs)
                }
            }
        };

        // 3. Optional compressed KV + cross-layer sharing + 2-level hierarchical DSA indexer.
        let mut all_kv = win_kv_slice;
        let mut all_idxs = win_idxs;
        if let Some(compress_len) = (start_pos + seq).checked_div(ratio) {
            let mut new_latent: Option<(usize, Vec<f32>)> = None;

            if c.is_kv_source(il) {
                *shared_kv_src = Some(il);
                new_latent = self.compress_kv(il, x, seq, start_pos, &mut caches[il])?;
            }

            let src_il = shared_kv_src.ok_or_else(|| {
                DeepSeek41Error::Shape(format!(
                    "layer {il} has compress_ratio={ratio} but no kv source"
                ))
            })?;

            // Indexer runs BEFORE RoPE is applied to `new_latent`.
            if c.is_index_source(il) {
                if compress_len == 0 {
                    *shared_topk = vec![Vec::new(); seq];
                } else {
                    *shared_topk = self.run_indexer(
                        il,
                        src_il,
                        x,
                        &qr,
                        new_latent.as_ref().map(|(s, v)| (*s, v.as_slice())),
                        seq,
                        start_pos,
                        win_n,
                        freqs,
                        caches,
                        shared_candidates,
                    )?;
                }
            }

            // Now RoPE `new_latent` and append to `caches[src_il].compress_kv`.
            if let Some((first_grp, mut lat)) = new_latent {
                let n_grp = lat.len() / hd;
                for g in 0..n_grp {
                    let pos = (first_grp + g) * ratio;
                    let f = &freqs[pos * half_r..(pos + 1) * half_r];
                    apply_rope_adjacent(&mut lat[g * hd + (hd - rd)..(g + 1) * hd], f, false);
                }
                caches[src_il].compress_kv[first_grp * hd..(first_grp + n_grp) * hd]
                    .copy_from_slice(&lat);
            }

            if compress_len > 0 {
                all_kv.extend_from_slice(&caches[src_il].compress_kv[..compress_len * hd]);
                for (dst, src) in all_idxs.iter_mut().zip(shared_topk.iter()) {
                    dst.extend_from_slice(src);
                }
            }
        }

        // 4. Sparse attention with `attn_sinks.weight` + inverse RoPE on output tail.
        let sinks = self.load_f32(&format!("blk.{il}.attn_sinks.weight"), nh)?;
        let scale = (hd as f32).recip().sqrt();
        let mut o = vec![0.0f32; seq * nh * hd];
        for ti in 0..seq {
            let idxs = &all_idxs[ti];
            for h_idx in 0..nh {
                let q_vec = &q[(ti * nh + h_idx) * hd..(ti * nh + h_idx + 1) * hd];
                let mut smax = -1e30f32;
                let mut scores = Vec::with_capacity(idxs.len());
                for &slot in idxs {
                    if slot < 0 {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let k_vec = &all_kv[slot as usize * hd..(slot as usize + 1) * hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q_vec[j] * k_vec[j];
                    }
                    let sc = dot * scale;
                    if sc > smax {
                        smax = sc;
                    }
                    scores.push(sc);
                }
                let mut sum_exp = (sinks[h_idx] - smax).exp();
                let o_dst = &mut o[(ti * nh + h_idx) * hd..(ti * nh + h_idx + 1) * hd];
                for (&slot, &sc) in idxs.iter().zip(&scores) {
                    if slot < 0 || !sc.is_finite() {
                        continue;
                    }
                    let p = (sc - smax).exp();
                    sum_exp += p;
                    let v_vec = &all_kv[slot as usize * hd..(slot as usize + 1) * hd];
                    for j in 0..hd {
                        o_dst[j] += p * v_vec[j];
                    }
                }
                let inv = sum_exp.recip();
                for v in o_dst.iter_mut() {
                    *v *= inv;
                }
                let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
                apply_rope_adjacent(&mut o_dst[hd - rd..hd], f, true);
            }
        }

        // 5. Grouped low-rank output projection: `attn_output_a.weight` `[group_in, o_lora_rank, o_groups]`
        //    followed by `attn_output_b.weight` `[o_groups * o_lora_rank, dim]`.
        let g_count = c.o_groups;
        let g_in = nh * hd / g_count;
        let g_out = c.o_lora_rank;
        let (oa_dims, oa_ty, oa_data) =
            self.tensor_raw(&format!("blk.{il}.attn_output_a.weight"))?;
        if oa_dims.len() != 3
            || oa_dims[0] as usize != g_in
            || oa_dims[1] as usize != g_out
            || oa_dims[2] as usize != g_count
        {
            return Err(DeepSeek41Error::Tensor {
                name: format!("blk.{il}.attn_output_a.weight"),
                msg: format!("unexpected dims {oa_dims:?}"),
            });
        }
        let slice_bytes = oa_data.len() / g_count;
        let mut o_mid = vec![0.0f32; seq * g_count * g_out];
        for g in 0..g_count {
            let mat = Matrix::new(
                oa_ty,
                g_in,
                g_out,
                &oa_data[g * slice_bytes..(g + 1) * slice_bytes],
            )
            .map_err(|e| DeepSeek41Error::Tensor {
                name: format!("blk.{il}.attn_output_a.weight"),
                msg: e.to_string(),
            })?;
            for ti in 0..seq {
                let src = &o[(ti * g_count + g) * g_in..(ti * g_count + g + 1) * g_in];
                let dst = &mut o_mid[(ti * g_count + g) * g_out..(ti * g_count + g + 1) * g_out];
                mat.matvec(src, dst).map_err(|e| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.attn_output_a.weight"),
                    msg: e.to_string(),
                })?;
            }
        }
        self.matmul_2d(&format!("blk.{il}.attn_output_b.weight"), &o_mid, seq)
    }

    fn compress_kv(
        &self,
        il: usize,
        x: &[f32],
        seq: usize,
        start_pos: usize,
        cache: &mut LayerCache,
    ) -> Result<Option<(usize, Vec<f32>)>, DeepSeek41Error> {
        let c = &self.cfg;
        let ratio = c.compress_ratios[il];
        let hd = c.head_dim;
        let kv = self.matmul_2d(&format!("blk.{il}.attn_compressor_kv.weight"), x, seq)?;
        let norm_w = self.load_f32(&format!("blk.{il}.attn_compressor_norm.weight"), hd)?;

        if ratio == 1 {
            let mut out = kv;
            rms_norm_rows(&mut out, &norm_w, hd, c.rms_eps);
            return Ok(Some((start_pos, out)));
        }

        let scores = self.matmul_2d(&format!("blk.{il}.attn_compressor_gate.weight"), x, seq)?;
        let first_grp = start_pos / ratio;
        let mut out = Vec::new();
        for ti in 0..seq {
            let pos = start_pos + ti;
            let slot = pos % ratio;
            cache.comp_kv_state[slot * hd..(slot + 1) * hd]
                .copy_from_slice(&kv[ti * hd..(ti + 1) * hd]);
            cache.comp_score_state[slot * hd..(slot + 1) * hd]
                .copy_from_slice(&scores[ti * hd..(ti + 1) * hd]);
            if (pos + 1) % ratio == 0 {
                let mut pooled = vec![0.0f32; hd];
                for d_i in 0..hd {
                    let mut smax = f32::NEG_INFINITY;
                    for r in 0..ratio {
                        let s = cache.comp_score_state[r * hd + d_i];
                        if s > smax {
                            smax = s;
                        }
                    }
                    let mut ssum = 0.0f32;
                    for r in 0..ratio {
                        ssum += (cache.comp_score_state[r * hd + d_i] - smax).exp();
                    }
                    let mut acc = 0.0f32;
                    for r in 0..ratio {
                        let w = (cache.comp_score_state[r * hd + d_i] - smax).exp() / ssum;
                        acc += w * cache.comp_kv_state[r * hd + d_i];
                    }
                    pooled[d_i] = acc;
                }
                rms_norm_rows(&mut pooled, &norm_w, hd, c.rms_eps);
                out.extend_from_slice(&pooled);
            }
        }
        if out.is_empty() {
            Ok(None)
        } else {
            Ok(Some((first_grp, out)))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_indexer(
        &self,
        il: usize,
        src_il: usize,
        x: &[f32],
        qr: &[f32],
        new_latent: Option<(usize, &[f32])>,
        seq: usize,
        start_pos: usize,
        offset: usize,
        freqs: &[(f32, f32)],
        caches: &mut [LayerCache],
        shared_candidates: &mut Vec<Vec<bool>>,
    ) -> Result<Vec<Vec<i32>>, DeepSeek41Error> {
        let c = &self.cfg;
        let ratio = c.compress_ratios[il];
        let ih = c.index_n_heads;
        let id = c.index_head_dim;
        let rd = c.qk_rope_head_dim;
        let half_r = rd / 2;
        let end_pos = start_pos + seq;
        let n_comp = end_pos / ratio;

        // Append index keys on KV-source layers.
        if c.is_kv_source(il)
            && let Some((first_grp, lat)) = new_latent
        {
            let n_grp = lat.len() / c.head_dim;
            let mut k = self.matmul_2d(&format!("blk.{il}.indexer.attn_k.weight"), lat, n_grp)?;
            let kn = self.load_f32(&format!("blk.{il}.indexer.k_norm.weight"), id)?;
            rms_norm_rows(&mut k, &kn, id, c.rms_eps);
            for g in 0..n_grp {
                let pos = (first_grp + g) * ratio;
                let f = &freqs[pos * half_r..(pos + 1) * half_r];
                apply_rope_adjacent(&mut k[g * id + (id - rd)..(g + 1) * id], f, false);
            }
            caches[src_il].index_k[first_grp * id..(first_grp + n_grp) * id].copy_from_slice(&k);
        }

        let mut iq = self.matmul_2d(&format!("blk.{il}.indexer.attn_q_b.weight"), qr, seq)?;
        for ti in 0..seq {
            let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
            for h_idx in 0..ih {
                apply_rope_adjacent(
                    &mut iq[(ti * ih + h_idx) * id + (id - rd)..(ti * ih + h_idx + 1) * id],
                    f,
                    false,
                );
            }
        }
        let mut weights = self.matmul_2d(&format!("blk.{il}.indexer.proj.weight"), x, seq)?;
        let w_scale = (id as f32).recip().sqrt() * (ih as f32).recip().sqrt();
        for w in &mut weights {
            *w *= w_scale;
        }

        let index_k = &caches[src_il].index_k[..n_comp * id];
        let is_cand_src = c.candidate_source_layer == Some(il);
        let uses_cands = c.candidate_source_layer.is_some_and(|s| il > s);

        let mut all_scores = vec![vec![f32::NEG_INFINITY; n_comp]; seq];
        for ti in 0..seq {
            let comp_len = (start_pos + ti + 1) / ratio;
            for kp in 0..comp_len {
                if uses_cands && !shared_candidates[ti][kp] {
                    continue;
                }
                let kv = &index_k[kp * id..(kp + 1) * id];
                let mut sum = 0.0f32;
                for h_idx in 0..ih {
                    let qv = &iq[(ti * ih + h_idx) * id..(ti * ih + h_idx + 1) * id];
                    let mut dot = 0.0f32;
                    for j in 0..id {
                        dot += qv[j] * kv[j];
                    }
                    if dot > 0.0 {
                        sum += dot * weights[ti * ih + h_idx];
                    }
                }
                all_scores[ti][kp] = sum;
            }
        }

        if is_cand_src {
            *shared_candidates = (0..seq)
                .map(|ti| {
                    let comp_len = (start_pos + ti + 1) / ratio;
                    select_candidate_blocks(
                        &all_scores[ti],
                        comp_len,
                        c.candidate_topk_blocks,
                        c.candidate_block_size,
                    )
                })
                .collect();
        }

        let topk = c.index_topk.min(n_comp);
        let mut out = Vec::with_capacity(seq);
        for (ti, scores_ti) in all_scores.iter().enumerate() {
            let comp_len = (start_pos + ti + 1) / ratio;
            let mut order: Vec<usize> = (0..n_comp).collect();
            order.sort_by(|&a, &b| scores_ti[b].total_cmp(&scores_ti[a]).then(a.cmp(&b)));
            order.truncate(topk);
            order.sort_unstable();
            let row = order
                .into_iter()
                .map(|p| {
                    if p < comp_len {
                        (p + offset) as i32
                    } else {
                        -1
                    }
                })
                .collect();
            out.push(row);
        }
        Ok(out)
    }

    fn moe(&self, il: usize, x: &[f32], seq: usize) -> Result<Vec<f32>, DeepSeek41Error> {
        let c = &self.cfg;
        let d = c.n_embd;
        let ff = c.moe_ff;
        let ne = c.n_expert;
        let topk = c.n_expert_used.min(ne);
        let limit_exp = c.swiglu_clamp_exp.get(il).copied().unwrap_or(0.0);
        let limit_sh = c.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0);

        let logits = self.matmul_2d(&format!("blk.{il}.ffn_gate_inp.weight"), x, seq)?;
        let bias = self.load_f32(&format!("blk.{il}.exp_probs_b.bias"), ne)?;

        // Expert 3D tensors `[in, out, n_expert]`.
        let (gd, gt, gdata) = self.tensor_raw(&format!("blk.{il}.ffn_gate_exps.weight"))?;
        let (ud, ut, udata) = self.tensor_raw(&format!("blk.{il}.ffn_up_exps.weight"))?;
        let (dd, dt, ddata) = self.tensor_raw(&format!("blk.{il}.ffn_down_exps.weight"))?;
        let g_stride = gdata.len() / ne;
        let u_stride = udata.len() / ne;
        let d_stride = ddata.len() / ne;

        let sh_gate = self.load_mat(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
        let sh_up = self.load_mat(&format!("blk.{il}.ffn_up_shexp.weight"))?;
        let sh_down = self.load_mat(&format!("blk.{il}.ffn_down_shexp.weight"))?;

        let mut y = vec![0.0f32; seq * d];
        let mut h_gate = vec![0.0f32; ff];
        let mut h_up = vec![0.0f32; ff];
        let mut e_out = vec![0.0f32; d];

        for ti in 0..seq {
            let xt = &x[ti * d..(ti + 1) * d];
            let lt = &logits[ti * ne..(ti + 1) * ne];

            let scores: Vec<f32> = lt
                .iter()
                .map(|&v| match c.expert_gating_func {
                    2 => 1.0 / (1.0 + (-v).exp()), // sigmoid
                    _ => softplus(v).sqrt(),       // sqrtsoftplus (4)
                })
                .collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| {
                (scores[b] + bias[b])
                    .total_cmp(&(scores[a] + bias[a]))
                    .then(a.cmp(&b))
            });
            order.truncate(topk);
            let mut weights: Vec<f32> = order.iter().map(|&e| scores[e]).collect();
            if c.expert_weights_norm && topk > 1 {
                let s = weights.iter().sum::<f32>() + 1e-20;
                for w in &mut weights {
                    *w /= s;
                }
            }
            for w in &mut weights {
                *w *= c.expert_weights_scale;
            }

            let yt = &mut y[ti * d..(ti + 1) * d];
            for (&e, &w) in order.iter().zip(&weights) {
                let gm = Matrix::new(
                    gt,
                    gd[0] as usize,
                    gd[1] as usize,
                    &gdata[e * g_stride..(e + 1) * g_stride],
                )
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_gate_exps.weight"),
                    msg: err.to_string(),
                })?;
                let um = Matrix::new(
                    ut,
                    ud[0] as usize,
                    ud[1] as usize,
                    &udata[e * u_stride..(e + 1) * u_stride],
                )
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_up_exps.weight"),
                    msg: err.to_string(),
                })?;
                let dm = Matrix::new(
                    dt,
                    dd[0] as usize,
                    dd[1] as usize,
                    &ddata[e * d_stride..(e + 1) * d_stride],
                )
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_down_exps.weight"),
                    msg: err.to_string(),
                })?;

                gm.matvec(xt, &mut h_gate)
                    .map_err(|err| DeepSeek41Error::Tensor {
                        name: format!("blk.{il}.ffn_gate_exps.weight"),
                        msg: err.to_string(),
                    })?;
                um.matvec(xt, &mut h_up)
                    .map_err(|err| DeepSeek41Error::Tensor {
                        name: format!("blk.{il}.ffn_up_exps.weight"),
                        msg: err.to_string(),
                    })?;
                clamped_swiglu(&mut h_gate, &h_up, limit_exp, w);
                dm.matvec(&h_gate, &mut e_out)
                    .map_err(|err| DeepSeek41Error::Tensor {
                        name: format!("blk.{il}.ffn_down_exps.weight"),
                        msg: err.to_string(),
                    })?;
                for j in 0..d {
                    yt[j] += e_out[j];
                }
            }

            // Shared expert
            sh_gate
                .matvec(xt, &mut h_gate)
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_gate_shexp.weight"),
                    msg: err.to_string(),
                })?;
            sh_up
                .matvec(xt, &mut h_up)
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_up_shexp.weight"),
                    msg: err.to_string(),
                })?;
            clamped_swiglu(&mut h_gate, &h_up, limit_sh, 1.0);
            sh_down
                .matvec(&h_gate, &mut e_out)
                .map_err(|err| DeepSeek41Error::Tensor {
                    name: format!("blk.{il}.ffn_down_shexp.weight"),
                    msg: err.to_string(),
                })?;
            for j in 0..d {
                yt[j] += e_out[j];
            }
        }
        Ok(y)
    }
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub(crate) fn clamped_swiglu(gate: &mut [f32], up: &[f32], limit: f32, weight: f32) {
    for (g, &u) in gate.iter_mut().zip(up) {
        let mut gv = *g;
        let mut uv = u;
        if limit > 0.0 {
            uv = uv.clamp(-limit, limit);
            gv = gv.min(limit);
        }
        let silu = gv / (1.0 + (-gv).exp());
        *g = weight * silu * uv;
    }
}

pub(crate) fn rms_norm_rows(x: &mut [f32], w: &[f32], dim: usize, eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let rsqrt = (ms + eps).sqrt().recip();
        for (v, &ww) in row.iter_mut().zip(w) {
            *v = *v * rsqrt * ww;
        }
    }
}

pub(crate) fn hc_pre(h: &[f32], pre_mix: &[f32], seq: usize, hc: usize, d: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; seq * d];
    for ti in 0..seq {
        let yt = &mut y[ti * d..(ti + 1) * d];
        for copy in 0..hc {
            let w = pre_mix[ti * hc + copy];
            let src = &h[(ti * hc + copy) * d..(ti * hc + copy + 1) * d];
            for j in 0..d {
                yt[j] += w * src[j];
            }
        }
    }
    y
}

pub(crate) fn hc_post(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    seq: usize,
    hc: usize,
    d: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; seq * hc * d];
    for ti in 0..seq {
        let xt = &x[ti * d..(ti + 1) * d];
        for dst_copy in 0..hc {
            let dst = &mut y[(ti * hc + dst_copy) * d..(ti * hc + dst_copy + 1) * d];
            let pw = post[ti * hc + dst_copy];
            for j in 0..d {
                dst[j] = pw * xt[j];
            }
            for src_copy in 0..hc {
                // `comb[src_copy, dst_copy]` matches `torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)`
                let cw = comb[ti * hc * hc + src_copy * hc + dst_copy];
                let r = &residual[(ti * hc + src_copy) * d..(ti * hc + src_copy + 1) * d];
                for j in 0..d {
                    dst[j] += cw * r[j];
                }
            }
        }
    }
    y
}

pub(crate) fn precompute_freqs(
    dim: usize,
    seqlen: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<(f32, f32)> {
    let half = dim / 2;
    let mut freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32))
        .collect();
    if original_seq_len > 0 && factor > 1.0 {
        let corrected = |rot: f32| -> f32 {
            dim as f32 * (original_seq_len as f32 / (rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected(beta_fast).floor().max(0.0);
        let high = corrected(beta_slow).ceil().min((dim - 1) as f32);
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + *f * smooth;
        }
    }
    let mut table = Vec::with_capacity(seqlen * half);
    for pos in 0..seqlen {
        for &f in &freqs {
            let ang = pos as f32 * f;
            table.push((ang.cos(), ang.sin()));
        }
    }
    table
}

pub(crate) fn apply_rope_adjacent(x: &mut [f32], freqs: &[(f32, f32)], inverse: bool) {
    for (pair, &(cos, sin)) in x.chunks_exact_mut(2).zip(freqs) {
        let s = if inverse { -sin } else { sin };
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * cos - b * s;
        pair[1] = a * s + b * cos;
    }
}

pub(crate) fn select_candidate_blocks(
    logits: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = logits.len();
    if width == 0 || compress_len == 0 {
        return vec![false; width];
    }
    let bs = block_size.max(1);
    let num_blocks = width.div_ceil(bs);
    let mut scores = vec![f32::NEG_INFINITY; num_blocks];
    for (i, &v) in logits.iter().enumerate() {
        let b = i / bs;
        if v > scores[b] {
            scores[b] = v;
        }
    }
    let last = (compress_len - 1) / bs;
    if last < num_blocks {
        scores[last] = f32::INFINITY;
    }
    let mut order: Vec<usize> = (0..num_blocks).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(topk_blocks.min(num_blocks));
    let mut keep = vec![false; width];
    for b in order {
        if scores[b] > f32::NEG_INFINITY {
            let lo = b * bs;
            let hi = (lo + bs).min(width);
            keep[lo..hi].fill(true);
        }
    }
    keep
}

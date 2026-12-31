//! Backend-accelerated (`CUDA`, `SYCL`, `Vulkan`, `CPU`) DeepSeek-V4.1 engine with VRAM-budgeted
//! dynamic LRU expert caching and `--ple` Engram support.
//!
//! Uses [`rustico_backend::Backend`] exclusively (no CUDA/SYCL types outside their crates).
//! Dense projections, attention/indexer projections, shared experts, and `output.weight` live on
//! the device; routed MoE experts use a per-layer LRU VRAM cache bounded by `vram_budget`,
//! falling back to CPU `mmap` reads for cold experts when the full 552B backbone exceeds VRAM.

use std::collections::HashMap;

use rustico_backend::{Backend, QTensor};
use rustico_cpu::reference::Matrix;
use rustico_gguf::{GgmlType, GgufModel};

use crate::config::DeepSeek41Config;
use crate::cpu::{
    DeepSeek41Error, DeepSeek41State, HcMixes, apply_rope_adjacent, clamped_swiglu, hc_post,
    hc_pre, precompute_freqs, rms_norm_rows, select_candidate_blocks, softplus,
};
use crate::engram::PleTable;

struct PreparedExpert<'m, B: Backend + 'm> {
    gate: B::Matrix<'m>,
    up: B::Matrix<'m>,
    down: B::Matrix<'m>,
    last_used: u64,
}

struct LayerWeights<'m, B: Backend + 'm> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_a: B::Matrix<'m>,
    q_a_norm: Vec<f32>,
    q_b: B::Matrix<'m>,
    kv: B::Matrix<'m>,
    kv_a_norm: Vec<f32>,
    sinks: Vec<f32>,
    o_a_groups: Vec<B::Matrix<'m>>,
    o_b: B::Matrix<'m>,

    // Optional compressor & indexer
    comp_kv: Option<B::Matrix<'m>>,
    comp_gate: Option<B::Matrix<'m>>,
    comp_norm: Option<Vec<f32>>,
    idx_k: Option<B::Matrix<'m>>,
    idx_k_norm: Option<Vec<f32>>,
    idx_q_b: Option<B::Matrix<'m>>,
    idx_proj: Option<B::Matrix<'m>>,

    // mHC
    hc_attn_fn: B::Matrix<'m>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_ffn_fn: B::Matrix<'m>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: Vec<f32>,

    // Optional Engram
    engram_kv: Option<B::Matrix<'m>>,
    engram_gate: Option<Vec<f32>>,

    // MoE router + shared expert
    gate_inp: B::Matrix<'m>,
    exp_bias: Vec<f32>,
    sh_gate: B::Matrix<'m>,
    sh_up: B::Matrix<'m>,
    sh_down: B::Matrix<'m>,

    // Raw 3D routed-expert slices for dynamic VRAM LRU / CPU fallback
    gate_exps: (usize, usize, GgmlType, &'m [u8]),
    up_exps: (usize, usize, GgmlType, &'m [u8]),
    down_exps: (usize, usize, GgmlType, &'m [u8]),
    vram_experts: HashMap<usize, PreparedExpert<'m, B>>,
}

/// GPU/CPU hybrid engine for `deepseek41`, generic over any [`Backend`].
pub struct DeepSeek41Gpu<'m, 'p, B: Backend + 'm> {
    dev: B,
    pub cfg: DeepSeek41Config,
    model: &'m GgufModel,
    ple: Option<PleTable<'p>>,
    layers: Vec<LayerWeights<'m, B>>,
    out_norm: Vec<f32>,
    out_mat: B::Matrix<'m>,
    rope_win: Vec<(f32, f32)>,
    rope_comp: Vec<(f32, f32)>,
    ctx: usize,
    max_vram_experts_per_layer: usize,
    tick: u64,
    pub gpu_expert_hits: u64,
    pub cpu_expert_runs: u64,
}

fn b_err<E: std::fmt::Display>(name: &str, e: E) -> DeepSeek41Error {
    DeepSeek41Error::Tensor {
        name: name.to_owned(),
        msg: e.to_string(),
    }
}

fn load_f32(model: &GgufModel, name: &str, expected: usize) -> Result<Vec<f32>, DeepSeek41Error> {
    let info = model
        .tensor(name)
        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
    let data = model
        .tensor_data(name)
        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    if total != expected {
        return Err(DeepSeek41Error::Tensor {
            name: name.to_owned(),
            msg: format!("expected {expected} elements, got {total}"),
        });
    }
    let m = Matrix::new(info.ty, total, 1, data).map_err(|e| b_err(name, e))?;
    let mut out = vec![0.0f32; total];
    m.row(0, &mut out).map_err(|e| b_err(name, e))?;
    Ok(out)
}

fn prep_mat<'m, B: Backend + 'm>(
    dev: &B,
    model: &'m GgufModel,
    name: &str,
) -> Result<(B::Matrix<'m>, u64), DeepSeek41Error> {
    let info = model
        .tensor(name)
        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
    let data = model
        .tensor_data(name)
        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.to_owned()))?;
    let cols = info.dims.first().copied().unwrap_or(0) as usize;
    let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
    let qt =
        QTensor::new(&info.name, info.ty, [cols, rows, 1], data).map_err(|e| b_err(name, e))?;
    let mat = dev.prepare_matrix(&qt).map_err(|e| b_err(name, e))?;
    Ok((mat, data.len() as u64))
}

impl<'m, 'p, B: Backend + 'm> DeepSeek41Gpu<'m, 'p, B> {
    /// Loads all dense weights onto `dev` and sizes the per-layer dynamic VRAM expert cache to fit
    /// within `vram_budget` bytes (`None` caches all experts on device).
    pub fn new(
        dev: B,
        cfg: DeepSeek41Config,
        model: &'m GgufModel,
        ple: Option<PleTable<'p>>,
        ctx: usize,
        vram_budget: Option<u64>,
    ) -> Result<Self, DeepSeek41Error> {
        let ctx = ctx.min(cfg.ctx_len).max(1);
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let hc = cfg.hc_mult;
        let mix_hc = (2 + hc) * hc;
        let ne = cfg.n_expert;

        let mut dense_bytes = 0u64;
        let out_norm = load_f32(model, "output_norm.weight", d)?;
        let (out_mat, b) = prep_mat(&dev, model, "output.weight")?;
        dense_bytes += b;

        let mut expert_bytes_per_layer = 0u64;
        let mut layers = Vec::with_capacity(cfg.n_layer);

        for il in 0..cfg.n_layer {
            let attn_norm = load_f32(model, &format!("blk.{il}.attn_norm.weight"), d)?;
            let ffn_norm = load_f32(model, &format!("blk.{il}.ffn_norm.weight"), d)?;
            let (q_a, b) = prep_mat(&dev, model, &format!("blk.{il}.attn_q_a.weight"))?;
            dense_bytes += b;
            let q_a_norm = load_f32(
                model,
                &format!("blk.{il}.attn_q_a_norm.weight"),
                cfg.q_lora_rank,
            )?;
            let (q_b, b) = prep_mat(&dev, model, &format!("blk.{il}.attn_q_b.weight"))?;
            dense_bytes += b;
            let (kv, b) = prep_mat(&dev, model, &format!("blk.{il}.attn_kv.weight"))?;
            dense_bytes += b;
            let kv_a_norm = load_f32(model, &format!("blk.{il}.attn_kv_a_norm.weight"), hd)?;
            let sinks = load_f32(model, &format!("blk.{il}.attn_sinks.weight"), nh)?;

            // Grouped `attn_output_a.weight` `[group_in, o_lora_rank, o_groups]`.
            let oa_name = format!("blk.{il}.attn_output_a.weight");
            let oa_info = model
                .tensor(&oa_name)
                .ok_or_else(|| DeepSeek41Error::MissingTensor(oa_name.clone()))?;
            let oa_data = model
                .tensor_data(&oa_name)
                .ok_or_else(|| DeepSeek41Error::MissingTensor(oa_name.clone()))?;
            let g_count = cfg.o_groups;
            let g_in = nh * hd / g_count;
            let g_out = cfg.o_lora_rank;
            let slice_bytes = oa_data.len() / g_count;
            let mut o_a_groups = Vec::with_capacity(g_count);
            for g in 0..g_count {
                let qt = QTensor::new(
                    &oa_info.name,
                    oa_info.ty,
                    [g_in, g_out, 1],
                    &oa_data[g * slice_bytes..(g + 1) * slice_bytes],
                )
                .map_err(|e| b_err(&oa_name, e))?;
                o_a_groups.push(dev.prepare_matrix(&qt).map_err(|e| b_err(&oa_name, e))?);
            }
            dense_bytes += oa_data.len() as u64;
            let (o_b, b) = prep_mat(&dev, model, &format!("blk.{il}.attn_output_b.weight"))?;
            dense_bytes += b;

            let ratio = cfg.compress_ratios[il];
            let (comp_kv, comp_gate, comp_norm, idx_k, idx_k_norm) = if ratio > 0
                && cfg.is_kv_source(il)
            {
                let (ckv, b1) =
                    prep_mat(&dev, model, &format!("blk.{il}.attn_compressor_kv.weight"))?;
                dense_bytes += b1;
                let cgate = if ratio > 1 {
                    let (cg, b2) = prep_mat(
                        &dev,
                        model,
                        &format!("blk.{il}.attn_compressor_gate.weight"),
                    )?;
                    dense_bytes += b2;
                    Some(cg)
                } else {
                    None
                };
                let cn = load_f32(model, &format!("blk.{il}.attn_compressor_norm.weight"), hd)?;
                let (ik, b3) = prep_mat(&dev, model, &format!("blk.{il}.indexer.attn_k.weight"))?;
                dense_bytes += b3;
                let ikn = load_f32(
                    model,
                    &format!("blk.{il}.indexer.k_norm.weight"),
                    cfg.index_head_dim,
                )?;
                (Some(ckv), cgate, Some(cn), Some(ik), Some(ikn))
            } else {
                (None, None, None, None, None)
            };

            let (idx_q_b, idx_proj) = if ratio > 0 && cfg.is_index_source(il) {
                let (iq, b1) = prep_mat(&dev, model, &format!("blk.{il}.indexer.attn_q_b.weight"))?;
                let (ip, b2) = prep_mat(&dev, model, &format!("blk.{il}.indexer.proj.weight"))?;
                dense_bytes += b1 + b2;
                (Some(iq), Some(ip))
            } else {
                (None, None)
            };

            let (hc_attn_fn, b1) = prep_mat(&dev, model, &format!("blk.{il}.hc_attn_fn.weight"))?;
            let hc_attn_base = load_f32(model, &format!("blk.{il}.hc_attn_base.weight"), mix_hc)?;
            let hc_attn_scale = load_f32(model, &format!("blk.{il}.hc_attn_scale.weight"), 3)?;
            let (hc_ffn_fn, b2) = prep_mat(&dev, model, &format!("blk.{il}.hc_ffn_fn.weight"))?;
            let hc_ffn_base = load_f32(model, &format!("blk.{il}.hc_ffn_base.weight"), mix_hc)?;
            let hc_ffn_scale = load_f32(model, &format!("blk.{il}.hc_ffn_scale.weight"), 3)?;
            dense_bytes += b1 + b2;

            let (engram_kv, engram_gate) = if cfg.ple_layer_index(il).is_some() {
                let (ekv, b) = prep_mat(&dev, model, &format!("blk.{il}.engram_kv.weight"))?;
                let eg = load_f32(model, &format!("blk.{il}.engram_gate.weight"), hc * d)?;
                dense_bytes += b;
                (Some(ekv), Some(eg))
            } else {
                (None, None)
            };

            let (gate_inp, b1) = prep_mat(&dev, model, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let exp_bias = load_f32(model, &format!("blk.{il}.exp_probs_b.bias"), ne)?;
            let (sh_gate, b2) = prep_mat(&dev, model, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let (sh_up, b3) = prep_mat(&dev, model, &format!("blk.{il}.ffn_up_shexp.weight"))?;
            let (sh_down, b4) = prep_mat(&dev, model, &format!("blk.{il}.ffn_down_shexp.weight"))?;
            dense_bytes += b1 + b2 + b3 + b4;

            let load_3d =
                |suffix: &str| -> Result<(usize, usize, GgmlType, &'m [u8]), DeepSeek41Error> {
                    let name = format!("blk.{il}.{suffix}");
                    let info = model
                        .tensor(&name)
                        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.clone()))?;
                    let data = model
                        .tensor_data(&name)
                        .ok_or_else(|| DeepSeek41Error::MissingTensor(name.clone()))?;
                    Ok((info.dims[0] as usize, info.dims[1] as usize, info.ty, data))
                };
            let gate_exps = load_3d("ffn_gate_exps.weight")?;
            let up_exps = load_3d("ffn_up_exps.weight")?;
            let down_exps = load_3d("ffn_down_exps.weight")?;
            if il == 0 {
                expert_bytes_per_layer =
                    ((gate_exps.3.len() + up_exps.3.len() + down_exps.3.len()) / ne) as u64;
            }

            layers.push(LayerWeights {
                attn_norm,
                ffn_norm,
                q_a,
                q_a_norm,
                q_b,
                kv,
                kv_a_norm,
                sinks,
                o_a_groups,
                o_b,
                comp_kv,
                comp_gate,
                comp_norm,
                idx_k,
                idx_k_norm,
                idx_q_b,
                idx_proj,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                engram_kv,
                engram_gate,
                gate_inp,
                exp_bias,
                sh_gate,
                sh_up,
                sh_down,
                gate_exps,
                up_exps,
                down_exps,
                vram_experts: HashMap::new(),
            });
        }

        // Size the per-layer VRAM LRU expert cache from `vram_budget`.
        let max_vram_experts_per_layer = match vram_budget {
            None => ne,
            Some(budget) => {
                // Keep 512 MiB headroom for scratch buffers & runtime.
                let headroom = 512u64 << 20;
                let avail = budget.saturating_sub(dense_bytes.saturating_add(headroom));
                let per_exp_all_layers = expert_bytes_per_layer.saturating_mul(cfg.n_layer as u64);
                avail
                    .checked_div(per_exp_all_layers)
                    .map_or(ne, |n| n.min(ne as u64) as usize)
            }
        };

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
            dev,
            cfg,
            model,
            ple,
            layers,
            out_norm,
            out_mat,
            rope_win,
            rope_comp,
            ctx,
            max_vram_experts_per_layer,
            tick: 0,
            gpu_expert_hits: 0,
            cpu_expert_runs: 0,
        })
    }

    pub fn config(&self) -> &DeepSeek41Config {
        &self.cfg
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub fn max_vram_experts_per_layer(&self) -> usize {
        self.max_vram_experts_per_layer
    }

    pub fn new_state(&self) -> DeepSeek41State {
        DeepSeek41State::new(&self.cfg, self.ctx)
    }

    fn dev_matmul(
        &self,
        mat: &B::Matrix<'m>,
        x: &[f32],
        seq: usize,
        out_dim: usize,
        label: &str,
    ) -> Result<Vec<f32>, DeepSeek41Error> {
        let mut bx = self.dev.alloc(x.len()).map_err(|e| b_err(label, e))?;
        self.dev.upload(x, &mut bx).map_err(|e| b_err(label, e))?;
        let mut by = self.dev.alloc(seq * out_dim).map_err(|e| b_err(label, e))?;
        self.dev
            .matmul(mat, &bx, &mut by, seq)
            .map_err(|e| b_err(label, e))?;
        let mut y = vec![0.0f32; seq * out_dim];
        self.dev
            .download(&by, &mut y)
            .map_err(|e| b_err(label, e))?;
        Ok(y)
    }

    /// Runs `tokens` starting at `st.pos`, returning the last token's logits (`[n_vocab]`).
    pub fn forward(
        &mut self,
        st: &mut DeepSeek41State,
        tokens: &[u32],
    ) -> Result<Vec<f32>, DeepSeek41Error> {
        let seq = tokens.len();
        if seq == 0 || st.pos + seq > self.ctx {
            return Err(DeepSeek41Error::Shape(format!(
                "{seq} tokens at pos {} exceeds ctx {}",
                st.pos, self.ctx
            )));
        }
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let start_pos = st.pos;

        let engram_hashes = self
            .cfg
            .ple
            .as_ref()
            .map(|ple| st.engram_hash.push_and_hash(ple, tokens, start_pos, None));

        // Token embeddings -> expand to `hc` parallel residual streams.
        let emb_info = self
            .model
            .tensor("token_embd.weight")
            .ok_or_else(|| DeepSeek41Error::MissingTensor("token_embd.weight".into()))?;
        let emb_data = self
            .model
            .tensor_data("token_embd.weight")
            .ok_or_else(|| DeepSeek41Error::MissingTensor("token_embd.weight".into()))?;
        let emb_mat = Matrix::new(
            emb_info.ty,
            emb_info.dims[0] as usize,
            emb_info.dims[1] as usize,
            emb_data,
        )
        .map_err(|e| b_err("token_embd.weight", e))?;

        let mut h = vec![0.0f32; seq * hc * d];
        let mut row = vec![0.0f32; d];
        for (ti, &tok) in tokens.iter().enumerate() {
            emb_mat
                .row(tok as usize, &mut row)
                .map_err(|e| b_err("token_embd.weight", e))?;
            for copy in 0..hc {
                h[(ti * hc + copy) * d..(ti * hc + copy + 1) * d].copy_from_slice(&row);
            }
        }

        let mut pre_mix = vec![0.0f32; seq * hc];
        for ti in 0..seq {
            pre_mix[ti * hc] = 1.0;
        }

        let mut shared_kv_src: Option<usize> = None;
        let mut shared_topk: Vec<Vec<i32>> = Vec::new();
        let mut shared_candidates: Vec<Vec<bool>> = Vec::new();

        for il in 0..self.cfg.n_layer {
            if let (Some(ple_cfg), Some(ple_tbl), Some(hashes), Some(ple_li)) = (
                &self.cfg.ple,
                &self.ple,
                &engram_hashes,
                self.cfg.ple_layer_index(il),
            ) {
                let n_layers = ple_cfg.layers.len();
                let n_cols = ple_cfg.n_hash_cols();
                let in_dim = n_cols * ple_cfg.head_dim;
                let mut lookup_buf = vec![0.0f32; seq * in_dim];
                for ti in 0..seq {
                    let h_slice = &hashes
                        [(ti * n_layers + ple_li) * n_cols..(ti * n_layers + ple_li + 1) * n_cols];
                    ple_tbl.lookup(h_slice, &mut lookup_buf[ti * in_dim..(ti + 1) * in_dim])?;
                }
                let ekv = self.layers[il].engram_kv.as_ref().unwrap();
                let kv = self.dev_matmul(ekv, &lookup_buf, seq, (hc + 1) * d, "engram_kv")?;
                let gate_w = self.layers[il].engram_gate.as_ref().unwrap();
                let kv_stride = (hc + 1) * d;
                let inv_sqrt_d = (d as f32).recip().sqrt();
                for ti in 0..seq {
                    let kv_t = &kv[ti * kv_stride..(ti + 1) * kv_stride];
                    let val = &kv_t[hc * d..(hc + 1) * d];
                    for copy in 0..hc {
                        let key = &kv_t[copy * d..(copy + 1) * d];
                        let gw = &gate_w[copy * d..(copy + 1) * d];
                        let h_slot = &mut h[(ti * hc + copy) * d..(ti * hc + copy + 1) * d];
                        let h_ms = h_slot.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                        let k_ms = key.iter().map(|&v| v * v).sum::<f32>() / d as f32;
                        let rstd = (h_ms + self.cfg.rms_eps).sqrt().recip()
                            * (k_ms + self.cfg.rms_eps).sqrt().recip();
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += h_slot[j] * gw[j] * key[j];
                        }
                        dot *= rstd * inv_sqrt_d;
                        let s = dot.abs().max(1e-6).sqrt().copysign(dot);
                        let g = 1.0 / (1.0 + (-s).exp());
                        for j in 0..d {
                            h_slot[j] += g * val[j];
                        }
                    }
                }
            }

            // ---- Attention sublayer with mHC ----
            let (attn_pre, attn_post, attn_comb) = self.hc_mixes(il, true, &h, seq)?;
            let mut x_in = hc_pre(&h, &pre_mix, seq, hc, d);
            rms_norm_rows(&mut x_in, &self.layers[il].attn_norm, d, self.cfg.rms_eps);

            let attn_out = self.attention(
                il,
                &x_in,
                seq,
                start_pos,
                st,
                &mut shared_kv_src,
                &mut shared_topk,
                &mut shared_candidates,
            )?;
            h = hc_post(&attn_out, &h, &attn_post, &attn_comb, seq, hc, d);

            // ---- MoE FFN sublayer with mHC ----
            let (ffn_pre, ffn_post, ffn_comb) = self.hc_mixes(il, false, &h, seq)?;
            let mut ffn_in = hc_pre(&h, &attn_pre, seq, hc, d);
            rms_norm_rows(&mut ffn_in, &self.layers[il].ffn_norm, d, self.cfg.rms_eps);

            let ffn_out = self.moe(il, &ffn_in, seq)?;
            h = hc_post(&ffn_out, &h, &ffn_post, &ffn_comb, seq, hc, d);
            pre_mix = ffn_pre;
        }

        let mut collapsed = hc_pre(&h, &pre_mix, seq, hc, d);
        let last = &mut collapsed[(seq - 1) * d..seq * d];
        rms_norm_rows(last, &self.out_norm, d, self.cfg.rms_eps);
        let logits = self.dev_matmul(&self.out_mat, last, 1, self.cfg.n_vocab, "output.weight")?;

        st.pos = start_pos + seq;
        Ok(logits)
    }

    fn hc_mixes(
        &self,
        il: usize,
        is_attn: bool,
        h: &[f32],
        seq: usize,
    ) -> Result<HcMixes, DeepSeek41Error> {
        let hc = self.cfg.hc_mult;
        let hc_dim = hc * self.cfg.n_embd;
        let mix_hc = (2 + hc) * hc;
        let lw = &self.layers[il];
        let (fn_mat, hc_base, hc_scale) = if is_attn {
            (&lw.hc_attn_fn, &lw.hc_attn_base, &lw.hc_attn_scale)
        } else {
            (&lw.hc_ffn_fn, &lw.hc_ffn_base, &lw.hc_ffn_scale)
        };
        let raw = self.dev_matmul(fn_mat, h, seq, mix_hc, "hc_fn")?;

        let mut pre = vec![0.0f32; seq * hc];
        let mut post = vec![0.0f32; seq * hc];
        let mut comb = vec![0.0f32; seq * hc * hc];

        for ti in 0..seq {
            let x = &h[ti * hc_dim..(ti + 1) * hc_dim];
            let ms = x.iter().map(|&v| v * v).sum::<f32>() / hc_dim as f32;
            let rsqrt = (ms + self.cfg.rms_eps).sqrt().recip();
            let m = &raw[ti * mix_hc..(ti + 1) * mix_hc];

            for j in 0..hc {
                let p = m[j] * rsqrt * hc_scale[0] + hc_base[j];
                pre[ti * hc + j] = 1.0 / (1.0 + (-p).exp()) + self.cfg.hc_eps;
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
                    mat[j * hc + k] = mat[j * hc + k] / rsum + self.cfg.hc_eps;
                }
            }
            for k in 0..hc {
                let csum: f32 = (0..hc).map(|j| mat[j * hc + k]).sum();
                let inv = (csum + self.cfg.hc_eps).recip();
                for j in 0..hc {
                    mat[j * hc + k] *= inv;
                }
            }
            for _ in 0..self.cfg.hc_sinkhorn_iters.saturating_sub(1) {
                for j in 0..hc {
                    let rsum: f32 = (0..hc).map(|k| mat[j * hc + k]).sum();
                    let inv = (rsum + self.cfg.hc_eps).recip();
                    for k in 0..hc {
                        mat[j * hc + k] *= inv;
                    }
                }
                for k in 0..hc {
                    let csum: f32 = (0..hc).map(|j| mat[j * hc + k]).sum();
                    let inv = (csum + self.cfg.hc_eps).recip();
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
        st: &mut DeepSeek41State,
        shared_kv_src: &mut Option<usize>,
        shared_topk: &mut Vec<Vec<i32>>,
        shared_candidates: &mut Vec<Vec<bool>>,
    ) -> Result<Vec<f32>, DeepSeek41Error> {
        let c = &self.cfg;
        let lw = &self.layers[il];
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

        let mut qr = self.dev_matmul(&lw.q_a, x, seq, c.q_lora_rank, "attn_q_a")?;
        rms_norm_rows(&mut qr, &lw.q_a_norm, c.q_lora_rank, c.rms_eps);
        let mut q = self.dev_matmul(&lw.q_b, &qr, seq, nh * hd, "attn_q_b")?;
        for ti in 0..seq {
            let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
            for h_idx in 0..nh {
                let q_tail = &mut q[(ti * nh + h_idx) * hd + (hd - rd)..(ti * nh + h_idx + 1) * hd];
                apply_rope_adjacent(q_tail, f, false);
            }
        }

        let mut kv_raw = self.dev_matmul(&lw.kv, x, seq, hd, "attn_kv")?;
        rms_norm_rows(&mut kv_raw, &lw.kv_a_norm, hd, c.rms_eps);
        for ti in 0..seq {
            let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
            apply_rope_adjacent(&mut kv_raw[ti * hd + (hd - rd)..(ti + 1) * hd], f, false);
        }

        let (win_kv_slice, win_n, win_idxs) =
            st.update_window(il, &kv_raw, seq, start_pos, win, hd);

        let mut all_kv = win_kv_slice;
        let mut all_idxs = win_idxs;
        if let Some(compress_len) = (start_pos + seq).checked_div(ratio) {
            let mut new_latent: Option<(usize, Vec<f32>)> = None;
            if c.is_kv_source(il) {
                *shared_kv_src = Some(il);
                let kv_c = self.dev_matmul(lw.comp_kv.as_ref().unwrap(), x, seq, hd, "comp_kv")?;
                let sc_c = match &lw.comp_gate {
                    Some(cg) => Some(self.dev_matmul(cg, x, seq, hd, "comp_gate")?),
                    None => None,
                };
                new_latent = st.update_compressor(
                    il,
                    &kv_c,
                    sc_c.as_deref(),
                    lw.comp_norm.as_ref().unwrap(),
                    seq,
                    start_pos,
                    ratio,
                    hd,
                    c.rms_eps,
                );
            }

            let src_il = shared_kv_src
                .ok_or_else(|| DeepSeek41Error::Shape(format!("layer {il} missing kv_source")))?;

            if c.is_index_source(il) {
                if compress_len == 0 {
                    *shared_topk = vec![Vec::new(); seq];
                } else {
                    let ih = c.index_n_heads;
                    let id = c.index_head_dim;
                    if c.is_kv_source(il)
                        && let Some((first_grp, ref lat)) = new_latent
                    {
                        let n_grp = lat.len() / hd;
                        let mut k =
                            self.dev_matmul(lw.idx_k.as_ref().unwrap(), lat, n_grp, id, "idx_k")?;
                        rms_norm_rows(&mut k, lw.idx_k_norm.as_ref().unwrap(), id, c.rms_eps);
                        for g in 0..n_grp {
                            let pos = (first_grp + g) * ratio;
                            let f = &freqs[pos * half_r..(pos + 1) * half_r];
                            apply_rope_adjacent(&mut k[g * id + (id - rd)..(g + 1) * id], f, false);
                        }
                        st.write_index_k(src_il, first_grp, &k, id);
                    }

                    let mut iq = self.dev_matmul(
                        lw.idx_q_b.as_ref().unwrap(),
                        &qr,
                        seq,
                        ih * id,
                        "idx_q_b",
                    )?;
                    for ti in 0..seq {
                        let f = &freqs[(start_pos + ti) * half_r..(start_pos + ti + 1) * half_r];
                        for h_idx in 0..ih {
                            apply_rope_adjacent(
                                &mut iq[(ti * ih + h_idx) * id + (id - rd)
                                    ..(ti * ih + h_idx + 1) * id],
                                f,
                                false,
                            );
                        }
                    }
                    let mut weights =
                        self.dev_matmul(lw.idx_proj.as_ref().unwrap(), x, seq, ih, "idx_proj")?;
                    let w_scale = (id as f32).recip().sqrt() * (ih as f32).recip().sqrt();
                    for w in &mut weights {
                        *w *= w_scale;
                    }

                    let index_k = st.index_k_slice(src_il, compress_len, id);
                    let is_cand_src = c.candidate_source_layer == Some(il);
                    let uses_cands = c.candidate_source_layer.is_some_and(|s| il > s);

                    let mut all_scores = vec![vec![f32::NEG_INFINITY; compress_len]; seq];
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
                    let topk = c.index_topk.min(compress_len);
                    let mut out = Vec::with_capacity(seq);
                    for (ti, scores_ti) in all_scores.iter().enumerate() {
                        let comp_len = (start_pos + ti + 1) / ratio;
                        let mut order: Vec<usize> = (0..compress_len).collect();
                        order.sort_by(|&a, &b| {
                            scores_ti[b].total_cmp(&scores_ti[a]).then(a.cmp(&b))
                        });
                        order.truncate(topk);
                        order.sort_unstable();
                        out.push(
                            order
                                .into_iter()
                                .map(|p| if p < comp_len { (p + win_n) as i32 } else { -1 })
                                .collect(),
                        );
                    }
                    *shared_topk = out;
                }
            }

            if let Some((first_grp, mut lat)) = new_latent {
                let n_grp = lat.len() / hd;
                for g in 0..n_grp {
                    let pos = (first_grp + g) * ratio;
                    let f = &freqs[pos * half_r..(pos + 1) * half_r];
                    apply_rope_adjacent(&mut lat[g * hd + (hd - rd)..(g + 1) * hd], f, false);
                }
                st.write_compress_kv(src_il, first_grp, &lat, hd);
            }

            if compress_len > 0 {
                all_kv.extend_from_slice(st.compress_kv_slice(src_il, compress_len, hd));
                for (dst, src) in all_idxs.iter_mut().zip(shared_topk.iter()) {
                    dst.extend_from_slice(src);
                }
            }
        }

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
                let mut sum_exp = (lw.sinks[h_idx] - smax).exp();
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

        let g_count = c.o_groups;
        let g_in = nh * hd / g_count;
        let g_out = c.o_lora_rank;
        let mut o_mid = vec![0.0f32; seq * g_count * g_out];
        for g in 0..g_count {
            let mut gx = vec![0.0f32; seq * g_in];
            for ti in 0..seq {
                gx[ti * g_in..(ti + 1) * g_in]
                    .copy_from_slice(&o[(ti * g_count + g) * g_in..(ti * g_count + g + 1) * g_in]);
            }
            let gy = self.dev_matmul(&lw.o_a_groups[g], &gx, seq, g_out, "attn_output_a")?;
            for ti in 0..seq {
                o_mid[(ti * g_count + g) * g_out..(ti * g_count + g + 1) * g_out]
                    .copy_from_slice(&gy[ti * g_out..(ti + 1) * g_out]);
            }
        }
        self.dev_matmul(&lw.o_b, &o_mid, seq, c.n_embd, "attn_output_b")
    }

    fn moe(&mut self, il: usize, x: &[f32], seq: usize) -> Result<Vec<f32>, DeepSeek41Error> {
        let d = self.cfg.n_embd;
        let ff = self.cfg.moe_ff;
        let ne = self.cfg.n_expert;
        let topk = self.cfg.n_expert_used.min(ne);
        let limit_exp = self.cfg.swiglu_clamp_exp.get(il).copied().unwrap_or(0.0);
        let limit_sh = self.cfg.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0);

        let logits = self.dev_matmul(&self.layers[il].gate_inp, x, seq, ne, "ffn_gate_inp")?;
        let mut sh_gate =
            self.dev_matmul(&self.layers[il].sh_gate, x, seq, ff, "ffn_gate_shexp")?;
        let sh_up = self.dev_matmul(&self.layers[il].sh_up, x, seq, ff, "ffn_up_shexp")?;
        for ti in 0..seq {
            clamped_swiglu(
                &mut sh_gate[ti * ff..(ti + 1) * ff],
                &sh_up[ti * ff..(ti + 1) * ff],
                limit_sh,
                1.0,
            );
        }
        let mut y =
            self.dev_matmul(&self.layers[il].sh_down, &sh_gate, seq, d, "ffn_down_shexp")?;

        let mut h_gate = vec![0.0f32; ff];
        let mut h_up = vec![0.0f32; ff];
        let mut e_out = vec![0.0f32; d];

        for ti in 0..seq {
            let xt = &x[ti * d..(ti + 1) * d];
            let lt = &logits[ti * ne..(ti + 1) * ne];
            let bias = &self.layers[il].exp_bias;

            let scores: Vec<f32> = lt
                .iter()
                .map(|&v| match self.cfg.expert_gating_func {
                    2 => 1.0 / (1.0 + (-v).exp()),
                    _ => softplus(v).sqrt(),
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
            if self.cfg.expert_weights_norm && topk > 1 {
                let s = weights.iter().sum::<f32>() + 1e-20;
                for w in &mut weights {
                    *w /= s;
                }
            }
            for w in &mut weights {
                *w *= self.cfg.expert_weights_scale;
            }

            for (&e, &w) in order.iter().zip(&weights) {
                self.tick += 1;
                if self.max_vram_experts_per_layer > 0 {
                    // Ensure expert `e` is resident in the per-layer VRAM LRU cache.
                    if !self.layers[il].vram_experts.contains_key(&e) {
                        if self.layers[il].vram_experts.len() >= self.max_vram_experts_per_layer
                            && let Some((&evict_id, _)) = self.layers[il]
                                .vram_experts
                                .iter()
                                .min_by_key(|(_, pe)| pe.last_used)
                        {
                            self.layers[il].vram_experts.remove(&evict_id);
                        }
                        let (gc, gr, gt, gd) = self.layers[il].gate_exps;
                        let (uc, ur, ut, ud) = self.layers[il].up_exps;
                        let (dc, dr, dt, dd) = self.layers[il].down_exps;
                        let gs = gd.len() / ne;
                        let us = ud.len() / ne;
                        let ds = dd.len() / ne;
                        let gqt = QTensor::new(
                            "ffn_gate_exps",
                            gt,
                            [gc, gr, 1],
                            &gd[e * gs..(e + 1) * gs],
                        )
                        .map_err(|err| b_err("ffn_gate_exps", err))?;
                        let uqt =
                            QTensor::new("ffn_up_exps", ut, [uc, ur, 1], &ud[e * us..(e + 1) * us])
                                .map_err(|err| b_err("ffn_up_exps", err))?;
                        let dqt = QTensor::new(
                            "ffn_down_exps",
                            dt,
                            [dc, dr, 1],
                            &dd[e * ds..(e + 1) * ds],
                        )
                        .map_err(|err| b_err("ffn_down_exps", err))?;
                        let gate = self
                            .dev
                            .prepare_matrix(&gqt)
                            .map_err(|err| b_err("ffn_gate_exps", err))?;
                        let up = self
                            .dev
                            .prepare_matrix(&uqt)
                            .map_err(|err| b_err("ffn_up_exps", err))?;
                        let down = self
                            .dev
                            .prepare_matrix(&dqt)
                            .map_err(|err| b_err("ffn_down_exps", err))?;
                        self.layers[il].vram_experts.insert(
                            e,
                            PreparedExpert {
                                gate,
                                up,
                                down,
                                last_used: self.tick,
                            },
                        );
                    } else if let Some(pe) = self.layers[il].vram_experts.get_mut(&e) {
                        pe.last_used = self.tick;
                    }
                    self.gpu_expert_hits += 1;
                    let pe = &self.layers[il].vram_experts[&e];
                    let mut g_out = self.dev_matmul(&pe.gate, xt, 1, ff, "exp_gate")?;
                    let u_out = self.dev_matmul(&pe.up, xt, 1, ff, "exp_up")?;
                    clamped_swiglu(&mut g_out, &u_out, limit_exp, w);
                    let d_out = self.dev_matmul(&pe.down, &g_out, 1, d, "exp_down")?;
                    let yt = &mut y[ti * d..(ti + 1) * d];
                    for j in 0..d {
                        yt[j] += d_out[j];
                    }
                } else {
                    // Cold CPU fallback directly from mmap'd GGUF.
                    self.cpu_expert_runs += 1;
                    let (gc, gr, gt, gd) = self.layers[il].gate_exps;
                    let (uc, ur, ut, ud) = self.layers[il].up_exps;
                    let (dc, dr, dt, dd) = self.layers[il].down_exps;
                    let gs = gd.len() / ne;
                    let us = ud.len() / ne;
                    let ds = dd.len() / ne;
                    let gm = Matrix::new(gt, gc, gr, &gd[e * gs..(e + 1) * gs])
                        .map_err(|err| b_err("ffn_gate_exps", err))?;
                    let um = Matrix::new(ut, uc, ur, &ud[e * us..(e + 1) * us])
                        .map_err(|err| b_err("ffn_up_exps", err))?;
                    let dm = Matrix::new(dt, dc, dr, &dd[e * ds..(e + 1) * ds])
                        .map_err(|err| b_err("ffn_down_exps", err))?;
                    gm.matvec(xt, &mut h_gate)
                        .map_err(|err| b_err("ffn_gate_exps", err))?;
                    um.matvec(xt, &mut h_up)
                        .map_err(|err| b_err("ffn_up_exps", err))?;
                    clamped_swiglu(&mut h_gate, &h_up, limit_exp, w);
                    dm.matvec(&h_gate, &mut e_out)
                        .map_err(|err| b_err("ffn_down_exps", err))?;
                    let yt = &mut y[ti * d..(ti + 1) * d];
                    for j in 0..d {
                        yt[j] += e_out[j];
                    }
                }
            }
        }
        Ok(y)
    }
}

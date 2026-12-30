//! Multi-Token Prediction (MTP, `mtp_layers.0`) drafter for NemoChonk (`Mistral 5 Nano`),
//! including the `drafter-shortcut` fix (normalizing `shortcut_moe_pre_norm` before adding
//! `attn_out` to `residual`) and optional Reduced Draft Head (32K token subset of `output.weight`
//! for 8× faster draft argmax, 100% lossless since the target model verifies over the full vocab).

use rustico_cpu::kernels::experts::{ExpertTensor, Pair};
use rustico_cpu::reference::Matrix;
use rustico_gguf::{GgmlType, GgufModel};

use crate::device::NemoDevice;
use crate::{
    Attention, Loader, MIN_WEIGHT_SUM, NemoChonk, Norm, State, Weight, WeightData, bytes_of,
    kv_row_bytes, prune_adaptive_topk, read_floats, top_experts, weight_error,
};

pub(crate) struct ReducedDraftHead<B> {
    weight: Weight<B>,
    ids: Vec<u32>,
    logits: B,
    argmax_scratch: B,
}

pub(crate) struct NemoMtp<B> {
    model: GgufModel,
    norm_e: Weight<B>,
    norm_h: Weight<B>,
    linear: Weight<B>,
    norm: Weight<B>,
    attn_norm: Weight<B>,
    attn: Attention<B>,
    ffn_norm: Weight<B>,
    pre_exp_norm: Weight<B>,
    routed_norm: Weight<B>,
    gate: Weight<B>,
    bias: Vec<f32>,
    latent_down: Weight<B>,
    latent_up: Weight<B>,
    shared_up: Weight<B>,
    shared_down: Weight<B>,
    expert_hidden: usize,
    /// When the base model fits 100% in VRAM (e.g. DGX Spark 128 GB), all 512 MTP layer 40
    /// MXFP4 experts are resident on device too (`(up, down)`), running 100% GPU with zero CPU hop.
    device_experts: Option<(B, B)>,
    draft_head: Option<ReducedDraftHead<B>>,
    // Scratch buffers sized for up to `chunk` tokens.
    h_in: B,
    cat: B,
    res: B,
    routed_in: B,
}

pub(crate) struct MtpState<B> {
    pub(crate) keys: B,
    pub(crate) values: B,
    pub(crate) index: B,
    pub(crate) kv_len: usize,
    pub(crate) hist_tok: Vec<u32>,
    pub(crate) hist_h: Vec<f32>,
}

impl<B> MtpState<B> {
    pub(crate) fn truncate(&mut self, pos: usize, n_embd: usize) {
        self.hist_tok.truncate(pos);
        self.hist_h.truncate(pos * n_embd);
        self.kv_len = self.kv_len.min(pos.saturating_sub(1));
    }
}

/// Builds a reduced draft LM head by copying only the selected rows of `output.weight`
/// directly in their native quantized GGUF format (zero re-quantization).
fn build_reduced_head<D: NemoDevice>(
    dev: &D,
    base_model: &GgufModel,
    ids: &[u32],
) -> Result<ReducedDraftHead<D::Buf>, D::Error> {
    let name = "output.weight";
    let (info, data) = base_model
        .tensor(name)
        .zip(base_model.tensor_data(name))
        .ok_or_else(|| weight_error::<D>(name, "missing"))?;
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    if ids.is_empty() {
        return Err(D::shape_error("draft vocab list is empty".into()));
    }
    let row_bytes = data.len() / rows;
    if row_bytes * rows != data.len() {
        return Err(weight_error::<D>(name, "non-uniform row bytes"));
    }
    let mut sub = Vec::with_capacity(ids.len() * row_bytes);
    for &id in ids {
        let r = id as usize;
        if r >= rows {
            return Err(D::shape_error(format!(
                "draft vocab id {r} out of range (n_vocab={rows})"
            )));
        }
        sub.extend_from_slice(&data[r * row_bytes..(r + 1) * row_bytes]);
    }
    let buf = dev.alloc(sub.len())?;
    dev.buf_write_at(&buf, 0, &sub)?;
    let weight_data = match dev.repack_matrix(info.ty, &buf, ids.len(), cols)? {
        Some((w, sc)) => WeightData::Packed(w, sc),
        None => WeightData::Raw(buf),
    };
    let weight = Weight {
        data: weight_data,
        ty: info.ty,
        rows: ids.len(),
        cols,
    };
    let logits = dev.alloc(4 * ids.len())?;
    let argmax_scratch = dev.alloc(4 * (2 * ids.len().div_ceil(16384) + 2))?;
    Ok(ReducedDraftHead {
        weight,
        ids: ids.to_vec(),
        logits,
        argmax_scratch,
    })
}

impl<D: NemoDevice> NemoChonk<'_, D> {
    /// Loads a standalone `nemochonk_mtp` GGUF (created by `rustico convert-nemochonk --mtp-only`)
    /// and optionally builds a reduced draft LM head over `draft_vocab` token IDs.
    /// When `experts_on_device` is true (e.g. DGX Spark / ≥48 GB VRAM where all base experts fit
    /// in VRAM), the 512 MTP MXFP4 experts (~1.7 GB) are uploaded to VRAM too for 100% GPU drafting.
    pub fn load_mtp(
        &mut self,
        mtp_model: GgufModel,
        draft_vocab: Option<&[u32]>,
        experts_on_device: bool,
    ) -> Result<(), D::Error> {
        let l = Loader {
            dev: &self.dev,
            model: &mtp_model,
        };
        let norm_e = l.weight("mtp.norm_e.weight")?;
        let norm_h = l.weight("mtp.norm_h.weight")?;
        let linear = l.weight("mtp.linear.weight")?;
        let norm = l.weight("mtp.norm.weight")?;
        let attn_norm = l.weight("mtp.attn_norm.weight")?;
        let attn = Attention {
            q: l.weight("mtp.attn_q.weight")?,
            k: l.weight("mtp.attn_k.weight")?,
            v: l.weight("mtp.attn_v.weight")?,
            out: l.weight("mtp.attn_output.weight")?,
            index_k: l.weight("mtp.indexer.attn_k.weight")?,
            index_norm: Norm {
                w: l.weight("mtp.indexer.k_norm.weight")?,
                b: l.weight("mtp.indexer.k_norm.bias")?,
            },
            q_b: l.weight("mtp.indexer.attn_q_b.weight")?,
            q_norm: Norm {
                w: l.weight("mtp.indexer.q_norm.weight")?,
                b: l.weight("mtp.indexer.q_norm.bias")?,
            },
            proj: l.weight("mtp.indexer.proj.weight")?,
        };
        let ffn_norm = l.weight("mtp.ffn_norm.weight")?;
        let pre_exp_norm = l.weight("mtp.ffn_pre_exp_norm.weight")?;
        let routed_norm = l.weight("mtp.ffn_routed_norm.weight")?;
        let gate = l.weight("mtp.ffn_gate_inp.weight")?;
        let (_, bias_ty, bias_data) = l.tensor("mtp.exp_probs_b.bias")?;
        if bias_ty != GgmlType::F32 {
            return Err(weight_error::<D>("mtp.exp_probs_b.bias", "expected F32"));
        }
        let bias: Vec<f32> = bias_data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let latent_down = l.weight("mtp.ffn_latent_down.weight")?;
        let latent_up = l.weight("mtp.ffn_latent_up.weight")?;
        let shared_up = l.weight("mtp.ffn_up_shexp.weight")?;
        let shared_down = l.weight("mtp.ffn_down_shexp.weight")?;

        let (up_dims, up_ty, up_data) = l.tensor("mtp.ffn_up_exps.weight")?;
        if up_ty != GgmlType::MXFP4 || up_dims.len() < 3 {
            return Err(weight_error::<D>(
                "mtp.ffn_up_exps.weight",
                "expected 3D MXFP4",
            ));
        }
        let expert_hidden = up_dims[1] as usize;
        let (_, _, down_data) = l.tensor("mtp.ffn_down_exps.weight")?;
        let device_experts = if experts_on_device {
            Some((l.upload(up_data)?, l.upload(down_data)?))
        } else {
            None
        };

        let draft_head = match draft_vocab {
            Some(ids) => Some(build_reduced_head(&self.dev, self.model, ids)?),
            None => None,
        };

        let n_embd = self.cfg.n_embd as usize;
        let t = self.chunk;
        let h_in = self.dev.alloc(4 * t * n_embd)?;
        let cat = self.dev.alloc(4 * t * 2 * n_embd)?;
        let res = self.dev.alloc(4 * t * n_embd)?;
        let routed_in = self.dev.alloc(4 * t * n_embd)?;

        self.dev.wait()?;
        self.mtp = Some(NemoMtp {
            model: mtp_model,
            norm_e,
            norm_h,
            linear,
            norm,
            attn_norm,
            attn,
            ffn_norm,
            pre_exp_norm,
            routed_norm,
            gate,
            bias,
            latent_down,
            latent_up,
            shared_up,
            shared_down,
            expert_hidden,
            device_experts,
            draft_head,
            h_in,
            cat,
            res,
            routed_in,
        });
        Ok(())
    }

    pub fn mtp_supported(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn alloc_mtp_state(&self) -> Result<MtpState<D::Buf>, D::Error> {
        let dim = self.cfg.head_dim as usize;
        let idim = self.cfg.indexer_head_dim as usize;
        let k_row = kv_row_bytes(dim, self.cache_k).unwrap_or(4 * dim);
        let v_row = kv_row_bytes(dim, self.cache_v).unwrap_or(4 * dim);
        let i_row = kv_row_bytes(idim, self.index_ty).unwrap_or(4 * idim);
        let keys = self.dev.alloc(self.ctx * k_row)?;
        let values = self.dev.alloc(self.ctx * v_row)?;
        let index = self.dev.alloc(self.ctx * i_row)?;
        self.dev.zero(&keys)?;
        self.dev.zero(&values)?;
        self.dev.zero(&index)?;
        Ok(MtpState {
            keys,
            values,
            index,
            kv_len: 0,
            hist_tok: Vec::new(),
            hist_h: Vec::new(),
        })
    }

    /// Runs `t` tokens through MTP layer 40 starting at KV position `pos`, given token IDs
    /// `toks` and corresponding target hidden states `h_host` (`t * n_embd` f32s).
    /// Leaves the final normalized MTP hidden state (`RMSNorm(residual + ffn_out, mtp.norm)`)
    /// in `self.w.x` (`t * n_embd` f32s).
    fn mtp_forward_chunk(
        &self,
        mtp: &NemoMtp<D::Buf>,
        kv: [&D::Buf; 3],
        pos: usize,
        toks: &[u32],
        h_host: &[f32],
    ) -> Result<(), D::Error> {
        let t = toks.len();
        let e = self.cfg.n_embd as usize;
        let eps = self.cfg.rms_eps;
        let n = t * e;

        // 1. Lookup token embeddings and upload both `e` and `h` to device.
        let emb_name = "token_embd.weight";
        let (dims, ty, data) = Loader {
            dev: &self.dev,
            model: self.model,
        }
        .tensor(emb_name)?;
        let embd = Matrix::new(ty, dims[0] as usize, dims[1] as usize, data)
            .map_err(|err| weight_error::<D>(emb_name, err))?;
        let mut e_host = vec![0.0f32; n];
        for (&tok, row) in toks.iter().zip(e_host.chunks_mut(e)) {
            embd.row(tok as usize, row)
                .map_err(|err| weight_error::<D>(emb_name, err))?;
        }
        self.dev.buf_write_async(&self.w.embd, &bytes_of(&e_host))?;
        self.dev.buf_write_async(&mtp.h_in, &bytes_of(h_host))?;

        // 2. RMSNorm(e, norm_e) and RMSNorm(h, norm_h), concatenate [e_norm | h_norm] per token.
        self.dev
            .rms_norm(&self.w.embd, mtp.norm_e.raw(), &self.w.x, t, e, eps)?;
        self.dev
            .rms_norm(&mtp.h_in, mtp.norm_h.raw(), &self.w.y, t, e, eps)?;
        for tok in 0..t {
            self.dev
                .copy(&self.w.x, 4 * tok * e, &mtp.cat, 4 * tok * 2 * e, 4 * e)?;
            self.dev.copy(
                &self.w.y,
                4 * tok * e,
                &mtp.cat,
                4 * (tok * 2 + 1) * e,
                4 * e,
            )?;
        }

        // 3. `res = mtp.linear([e_norm | h_norm])`
        self.mul(&mtp.linear, &mtp.cat, &mtp.res, t)?;

        // 4. Attention: `w.x = RMSNorm(res, attn_norm)` → `w.mixed = SparseMQA(w.x)`
        self.dev
            .rms_norm(&mtp.res, mtp.attn_norm.raw(), &self.w.x, t, e, eps)?;
        self.attention(&mtp.attn, kv, pos, t)?;

        // 5. Shortcut MoE pre-norm BEFORE adding `attn_out` to `res` (`drafter-shortcut.diff` fix!).
        self.dev
            .rms_norm(&mtp.res, mtp.pre_exp_norm.raw(), &mtp.routed_in, t, e, eps)?;

        // 6. `res = res + attn_out`, then `w.x = RMSNorm(res, ffn_norm)` for shared FFN.
        self.dev.add(&mtp.res, &self.w.mixed, &mtp.res, n)?;
        self.dev
            .rms_norm(&mtp.res, mtp.ffn_norm.raw(), &self.w.x, t, e, eps)?;

        // 7. Router + latent_down on `mtp.routed_in`, and shared FFN on `self.w.x`.
        self.dev.keep_input(&mtp.routed_in, t, e);
        let r = (|| {
            self.mul(&mtp.gate, &mtp.routed_in, &self.w.logits, t)?;
            self.mul(&mtp.latent_down, &mtp.routed_in, &self.w.latent, t)
        })();
        self.dev.release_input();
        r?;

        let n_expert = self.cfg.n_expert as usize;
        let lat = self.cfg.latent_dim as usize;
        let logits = read_floats(&self.dev, &self.w.logits, t * n_expert)?;
        let latent = read_floats(&self.dev, &self.w.latent, t * lat)?;

        // Shared FFN on GPU (enqueued while CPU runs the 1-layer routed experts!).
        let enqueue_shared = || -> Result<(), D::Error> {
            self.mul(&mtp.shared_up, &self.w.x, &self.w.hidden, t)?;
            self.dev
                .relu_sqr(&self.w.hidden, t * mtp.shared_up.rows, self.cfg.relu_clamp)?;
            self.mul(&mtp.shared_down, &self.w.hidden, &self.w.shared, t)?;
            self.dev.kick()
        };

        // Route experts (reuses `self.adaptive_topk` when enabled!).
        let c = &self.cfg;
        let mut uses: Vec<(usize, usize, f32)> = Vec::with_capacity(t * c.n_expert_used as usize);
        for (token, row_logits) in logits.chunks(n_expert).enumerate() {
            let prob = |v: f32| 1.0 / (1.0 + (-v).exp());
            let score: Vec<f32> = row_logits
                .iter()
                .zip(&mtp.bias)
                .map(|(&v, b)| if c.router_bias_on_logits { v } else { prob(v) } + b)
                .collect();
            let mut top = top_experts(&score, c.n_expert_used as usize);
            let mut weights: Vec<f32> = top.iter().map(|&ei| prob(row_logits[ei])).collect();
            if let Some(ak) = &self.adaptive_topk {
                prune_adaptive_topk(&mut top, &mut weights, ak, &[]);
            }
            if c.expert_norm {
                let sum = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
                weights.iter_mut().for_each(|w| *w /= sum);
            }
            if c.expert_scale != 0.0 {
                weights.iter_mut().for_each(|w| *w *= c.expert_scale);
            }
            uses.extend(top.iter().zip(weights).map(|(&ei, w)| (token, ei, w)));
        }

        if let Some((up_buf, down_buf)) = &mtp.device_experts {
            // 100% GPU path (DGX Spark / ≥48 GB VRAM): run shared FFN + all MTP routed experts on GPU.
            enqueue_shared()?;
            let dev_pairs: Vec<(u32, u32)> = uses
                .iter()
                .map(|&(token, ei, _)| (ei as u32, token as u32))
                .collect();
            if !dev_pairs.is_empty() {
                self.dev.mxfp4_experts(
                    up_buf,
                    down_buf,
                    lat,
                    mtp.expert_hidden,
                    &dev_pairs,
                    t,
                    &self.w.latent,
                    &self.w.experts_out,
                    &self.w.experts_pairs,
                    &self.w.experts_scratch,
                    self.cfg.relu_clamp,
                )?;
                let mut starts = vec![0u32; t + 1];
                let mut wts = Vec::with_capacity(uses.len());
                for &(token, _, wt) in &uses {
                    starts[token + 1] += 1;
                    wts.push(wt);
                }
                for tok in 0..t {
                    starts[tok + 1] += starts[tok];
                }
                self.dev.zero(&self.w.routed_sum)?;
                if !self.dev.combine_experts(
                    &self.w.experts_out,
                    &starts,
                    &wts,
                    &self.w.combine_meta,
                    &self.w.routed_sum,
                    t,
                    lat,
                )? {
                    let dev_out = read_floats(&self.dev, &self.w.experts_out, uses.len() * lat)?;
                    let mut sum_lat = vec![0.0f32; t * lat];
                    for (slot, &(token, _, wt)) in uses.iter().enumerate() {
                        let src = &dev_out[slot * lat..(slot + 1) * lat];
                        let dst = &mut sum_lat[token * lat..(token + 1) * lat];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += wt * s;
                        }
                    }
                    self.dev
                        .buf_write_async(&self.w.routed_sum, &bytes_of(&sum_lat))?;
                }
            } else {
                self.dev.zero(&self.w.routed_sum)?;
            }
        } else {
            let pairs: Vec<Pair> = uses
                .iter()
                .enumerate()
                .map(|(slot, &(token, ei, _))| Pair {
                    expert: ei as u32,
                    token: token as u32,
                    slot: slot as u32,
                })
                .collect();

            let ml = Loader {
                dev: &self.dev,
                model: &mtp.model,
            };
            let (_, _, up_data) = ml.tensor("mtp.ffn_up_exps.weight")?;
            let (_, _, down_data) = ml.tensor("mtp.ffn_down_exps.weight")?;
            let up = ExpertTensor {
                ty: GgmlType::MXFP4,
                data: up_data,
                rows: mtp.expert_hidden,
                cols: lat,
            };
            let down = ExpertTensor {
                ty: GgmlType::MXFP4,
                data: down_data,
                rows: lat,
                cols: mtp.expert_hidden,
            };

            let mut host_out = vec![0.0f32; pairs.len() * lat];
            let mut enqueued = Ok(());
            self.experts.run_beside(
                &up,
                &down,
                self.cfg.relu_clamp,
                &latent,
                &pairs,
                &mut host_out,
                &mut || enqueued = enqueue_shared(),
            );
            enqueued?;

            // Weighted combine in latent space → upload → routed_norm → latent_up.
            let mut sum_lat = vec![0.0f32; t * lat];
            for (slot, &(token, _, wt)) in uses.iter().enumerate() {
                let src = &host_out[slot * lat..(slot + 1) * lat];
                let dst = &mut sum_lat[token * lat..(token + 1) * lat];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += wt * s;
                }
            }
            self.dev
                .buf_write_async(&self.w.routed_sum, &bytes_of(&sum_lat))?;
        }
        self.dev.rms_norm(
            &self.w.routed_sum,
            mtp.routed_norm.raw(),
            &self.w.routed_sum,
            t,
            lat,
            eps,
        )?;
        self.mul(&mtp.latent_up, &self.w.routed_sum, &self.w.routed_out, t)?;

        // 8. `res = res + shared + routed_out`, then final `w.x = RMSNorm(res, mtp.norm)`.
        self.dev
            .add(&self.w.shared, &self.w.routed_out, &self.w.y, n)?;
        self.dev.add(&mtp.res, &self.w.y, &mtp.res, n)?;
        self.dev
            .rms_norm(&mtp.res, mtp.norm.raw(), &self.w.x, t, e, eps)?;
        Ok(())
    }

    /// Drafts up to `k` tokens autoregressively using the loaded MTP layer 40.
    pub fn mtp_draft(
        &mut self,
        st: &mut State<D::Buf>,
        last_tok: u32,
        k: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), D::Error> {
        out.clear();
        if self.mtp.is_none() || st.pos == 0 || k == 0 {
            return Ok(());
        }
        if st.mtp.is_none() {
            st.mtp = Some(self.alloc_mtp_state()?);
        }
        let mtp = self.mtp.as_ref().expect("checked");
        let e = self.cfg.n_embd as usize;
        let ms = st.mtp.as_mut().expect("allocated above");
        if ms.hist_h.len() < st.pos * e || ms.hist_tok.len() < st.pos {
            return Ok(());
        }

        // 1. Advance MTP KV cache for any committed target positions `kv_len .. st.pos - 1`.
        let target_kv = st.pos - 1;
        while ms.kv_len < target_kv {
            let take = (target_kv - ms.kv_len).min(self.chunk);
            let p0 = ms.kv_len;
            let toks = &ms.hist_tok[p0 + 1..p0 + 1 + take];
            let hs = &ms.hist_h[p0 * e..(p0 + take) * e];
            self.mtp_forward_chunk(mtp, [&ms.keys, &ms.values, &ms.index], p0, toks, hs)?;
            ms.kv_len += take;
        }

        // 2. Autoregressive drafting for `step in 0..k`.
        let mut tok_cur = last_tok;
        let mut h_cur = ms.hist_h[(st.pos - 1) * e..st.pos * e].to_vec();
        let base_pos = ms.kv_len;
        for step in 0..k {
            let pos = base_pos + step;
            if pos >= self.ctx {
                break;
            }
            self.mtp_forward_chunk(
                mtp,
                [&ms.keys, &ms.values, &ms.index],
                pos,
                &[tok_cur],
                &h_cur,
            )?;
            // Step 0 uses real `(last_tok, hist_h[st.pos - 1])`: commit its KV row permanently!
            if step == 0 {
                ms.kv_len = base_pos + 1;
            }
            // Select argmax via reduced 32K draft head (if loaded) or full `self.output`.
            let next_tok = if let Some(dh) = &mtp.draft_head {
                self.mul(&dh.weight, &self.w.x, &dh.logits, 1)?;
                let idx = match self
                    .dev
                    .argmax_row(&dh.logits, dh.ids.len(), &dh.argmax_scratch)?
                {
                    Some(i) => i as usize,
                    None => {
                        let logits = read_floats(&self.dev, &dh.logits, dh.ids.len())?;
                        (0..logits.len())
                            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
                            .unwrap_or(0)
                    }
                };
                dh.ids[idx]
            } else {
                let n_vocab = self.cfg.n_vocab as usize;
                self.mul(&self.output, &self.w.x, &self.w.out, 1)?;
                match self
                    .dev
                    .argmax_row(&self.w.out, n_vocab, &self.w.argmax_scratch)?
                {
                    Some(i) => i,
                    None => {
                        let logits = read_floats(&self.dev, &self.w.out, n_vocab)?;
                        (0..logits.len())
                            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
                            .unwrap_or(0) as u32
                    }
                }
            };
            out.push(next_tok);
            if step + 1 < k {
                tok_cur = next_tok;
                h_cur = read_floats(&self.dev, &self.w.x, e)?;
            }
        }
        Ok(())
    }
}

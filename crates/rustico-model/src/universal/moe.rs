//! Universal GPU/CPU engine for general MoE architectures (`qwen3moe`, `mixtral`, `deepseek2`).

use rustico_backend::blocks::{MoeDims, MoeViews};
use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgufModel;

use crate::moe_arch::{AttentionKind, GeneralMoeConfig, RouterKind};

use super::{
    DeviceScratch, UniversalError, apply_rope, axpy, gqa_attend, load_expert_matrices,
    load_f32_opt, load_f32_tensor, load_matrix, rms_norm_inplace, rms_norm_rows, route_experts,
    swiglu_inplace,
};

struct GqaWeights<'m, B: Backend + 'm> {
    wq: B::Matrix<'m>,
    wk: B::Matrix<'m>,
    wv: B::Matrix<'m>,
    wo: B::Matrix<'m>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct MlaWeights<'m, B: Backend + 'm> {
    wq: Option<B::Matrix<'m>>,
    wq_a: Option<B::Matrix<'m>>,
    wq_a_norm: Option<Vec<f32>>,
    wq_b: Option<B::Matrix<'m>>,
    wkv_a: B::Matrix<'m>,
    wkv_a_norm: Vec<f32>,
    wkv_b: B::Matrix<'m>,
    wo: B::Matrix<'m>,
}

enum AttnWeights<'m, B: Backend + 'm> {
    Gqa(Box<GqaWeights<'m, B>>),
    Mla(Box<MlaWeights<'m, B>>),
}

struct DenseFfn<'m, B: Backend + 'm> {
    wgate: B::Matrix<'m>,
    wup: B::Matrix<'m>,
    wdown: B::Matrix<'m>,
    n_ff: usize,
}

struct MoeFfn<'m, B: Backend + 'm> {
    gate_inp: B::Matrix<'m>,
    exp_probs_b: Option<Vec<f32>>,
    gate_exps: Vec<B::Matrix<'m>>,
    up_exps: Vec<B::Matrix<'m>>,
    down_exps: Vec<B::Matrix<'m>>,
    shared: Option<DenseFfn<'m, B>>,
}

enum FfnWeights<'m, B: Backend + 'm> {
    Dense(DenseFfn<'m, B>),
    /// Fast path: native GPU `Backend::moe_ffn` (used by `qwen3moe` / Qwen3-Coder-30B-A3B and
    /// `mixtral` with softmax top-k normalized routing, DPAS/XMX on B60, MMQ + expert cache on CUDA).
    NativeMoe(B::Moe<'m>),
    Moe(Box<MoeFfn<'m, B>>),
}

struct Layer<'m, B: Backend + 'm> {
    attn_norm: Vec<f32>,
    attn: AttnWeights<'m, B>,
    ffn_norm: Vec<f32>,
    ffn: FfnWeights<'m, B>,
}

#[derive(Clone)]
enum LayerKv {
    Gqa { k: Vec<f32>, v: Vec<f32> },
    Mla { latent: Vec<f32> },
}

#[derive(Clone)]
pub struct GeneralMoeGpuState {
    pub pos: usize,
    pub max_ctx: usize,
    kv: Vec<LayerKv>,
    last_hidden: Vec<f32>,
}

impl GeneralMoeGpuState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn rewind(&mut self, pos: usize) {
        self.pos = pos.min(self.pos);
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

pub struct GeneralMoeGpu<'m, B: Backend + 'm> {
    backend: B,
    cfg: GeneralMoeConfig,
    ctx: usize,
    embd: B::Embedding<'m>,
    layers: Vec<Layer<'m, B>>,
    output_norm: Vec<f32>,
    output: B::Matrix<'m>,
    mtp: Option<super::MtpHead<'m, B>>,
    control_vector: Option<crate::ControlVector>,
    capture_last: Option<Vec<Vec<f32>>>,
    scratch: DeviceScratch<B>,
}

impl<'m, B: Backend + 'm> GeneralMoeGpu<'m, B> {
    pub fn new(
        backend: B,
        cfg: GeneralMoeConfig,
        m: &'m GgufModel,
        ctx: usize,
    ) -> Result<Self, UniversalError<B::Error>> {
        let embd_qt = QTensor::from_model(m, "token_embd.weight")?;
        let embd = backend
            .prepare_embedding(&embd_qt)
            .map_err(UniversalError::Backend)?;
        let output = if cfg.tied_output {
            backend
                .prepare_matrix(&embd_qt)
                .map_err(UniversalError::Backend)?
        } else {
            load_matrix(&backend, m, "output.weight")?.0
        };
        let output_norm = load_f32_tensor(m, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let attn_norm = load_f32_tensor(m, &format!("blk.{i}.attn_norm.weight"))?;
            let attn = match &cfg.attention {
                AttentionKind::Gqa { .. } => AttnWeights::Gqa(Box::new(GqaWeights {
                    wq: load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0,
                    wk: load_matrix(&backend, m, &format!("blk.{i}.attn_k.weight"))?.0,
                    wv: load_matrix(&backend, m, &format!("blk.{i}.attn_v.weight"))?.0,
                    wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                    q_norm: load_f32_opt(m, &format!("blk.{i}.attn_q_norm.weight"))?,
                    k_norm: load_f32_opt(m, &format!("blk.{i}.attn_k_norm.weight"))?,
                })),
                AttentionKind::Mla { q_lora_rank, .. } => {
                    let (wq, wq_a, wq_a_norm, wq_b) = if *q_lora_rank > 0 {
                        (
                            None,
                            Some(load_matrix(&backend, m, &format!("blk.{i}.attn_q_a.weight"))?.0),
                            Some(load_f32_tensor(
                                m,
                                &format!("blk.{i}.attn_q_a_norm.weight"),
                            )?),
                            Some(load_matrix(&backend, m, &format!("blk.{i}.attn_q_b.weight"))?.0),
                        )
                    } else {
                        (
                            Some(load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0),
                            None,
                            None,
                            None,
                        )
                    };
                    AttnWeights::Mla(Box::new(MlaWeights {
                        wq,
                        wq_a,
                        wq_a_norm,
                        wq_b,
                        wkv_a: load_matrix(&backend, m, &format!("blk.{i}.attn_kv_a_mqa.weight"))?
                            .0,
                        wkv_a_norm: load_f32_tensor(m, &format!("blk.{i}.attn_kv_a_norm.weight"))?,
                        wkv_b: load_matrix(&backend, m, &format!("blk.{i}.attn_kv_b.weight"))?.0,
                        wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                    }))
                }
            };

            let ffn_norm = load_f32_tensor(m, &format!("blk.{i}.ffn_norm.weight"))?;
            let ffn = if i < cfg.n_leading_dense {
                let (wgate, _, n_ff) =
                    load_matrix(&backend, m, &format!("blk.{i}.ffn_gate.weight"))?;
                FfnWeights::Dense(DenseFfn {
                    wgate,
                    wup: load_matrix(&backend, m, &format!("blk.{i}.ffn_up.weight"))?.0,
                    wdown: load_matrix(&backend, m, &format!("blk.{i}.ffn_down.weight"))?.0,
                    n_ff,
                })
            } else if matches!(
                cfg.router,
                RouterKind::Softmax {
                    norm_topk_prob: true
                }
            ) && cfg.n_ff_shared == 0
                && m.tensor(&format!("blk.{i}.ffn_exp_probs_b.bias")).is_none()
            {
                let moe_dims = MoeDims {
                    n_expert: cfg.n_expert,
                    n_used: cfg.n_expert_used,
                };
                let views = MoeViews {
                    router: QTensor::from_model(m, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                    up: QTensor::from_model(m, &format!("blk.{i}.ffn_up_exps.weight"))?,
                    gate: QTensor::from_model(m, &format!("blk.{i}.ffn_gate_exps.weight"))?,
                    down: QTensor::from_model(m, &format!("blk.{i}.ffn_down_exps.weight"))?,
                    shared: None,
                };
                FfnWeights::NativeMoe(
                    backend
                        .prepare_moe(&moe_dims, &views)
                        .map_err(UniversalError::Backend)?,
                )
            } else {
                let shared = if cfg.n_ff_shared > 0
                    && m.tensor(&format!("blk.{i}.ffn_gate_shexp.weight"))
                        .is_some()
                {
                    let (wgate, _, n_ff) =
                        load_matrix(&backend, m, &format!("blk.{i}.ffn_gate_shexp.weight"))?;
                    Some(DenseFfn {
                        wgate,
                        wup: load_matrix(&backend, m, &format!("blk.{i}.ffn_up_shexp.weight"))?.0,
                        wdown: load_matrix(&backend, m, &format!("blk.{i}.ffn_down_shexp.weight"))?
                            .0,
                        n_ff,
                    })
                } else {
                    None
                };
                FfnWeights::Moe(Box::new(MoeFfn {
                    gate_inp: load_matrix(&backend, m, &format!("blk.{i}.ffn_gate_inp.weight"))?.0,
                    exp_probs_b: load_f32_opt(m, &format!("blk.{i}.ffn_exp_probs_b.bias"))?,
                    gate_exps: load_expert_matrices(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_gate_exps.weight"),
                    )?
                    .0,
                    up_exps: load_expert_matrices(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_up_exps.weight"),
                    )?
                    .0,
                    down_exps: load_expert_matrices(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_down_exps.weight"),
                    )?
                    .0,
                    shared,
                }))
            };

            layers.push(Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
            });
        }

        let max_attn = match cfg.attention {
            AttentionKind::Gqa { head_dim, .. } => cfg.n_head * head_dim,
            AttentionKind::Mla {
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                ..
            } => {
                cfg.n_head
                    * (qk_nope_head_dim + qk_rope_head_dim).max(qk_nope_head_dim + v_head_dim)
            }
        };
        let max_w = cfg
            .n_embd
            .max(cfg.n_ff_dense)
            .max(cfg.n_ff_expert)
            .max(cfg.n_ff_shared)
            .max(max_attn)
            .max(cfg.n_vocab);
        let scratch = DeviceScratch::new(&backend, max_w, max_w)?;

        let mtp = super::MtpHead::try_load(&backend, m, cfg.n_layer, cfg.n_embd, &output_norm)?;
        Ok(Self {
            backend,
            cfg,
            ctx,
            embd,
            layers,
            output_norm,
            output,
            mtp,
            control_vector: None,
            capture_last: None,
            scratch,
        })
    }

    pub fn set_control_vector(&mut self, cv: crate::ControlVector) {
        self.control_vector = Some(cv);
    }

    pub fn begin_capture(&mut self) {
        self.capture_last = Some(Vec::with_capacity(self.cfg.n_layer));
    }

    pub fn take_capture(&mut self) -> Vec<Vec<f32>> {
        self.capture_last.take().unwrap_or_default()
    }

    pub fn mtp_supported(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn mtp_draft(
        &mut self,
        st: &GeneralMoeGpuState,
        last: u32,
        k: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), UniversalError<B::Error>> {
        out.clear();
        let Some(mtp) = &self.mtp else {
            return Ok(());
        };
        if st.last_hidden.len() != self.cfg.n_embd {
            return Ok(());
        }
        let mut h = st.last_hidden.clone();
        let mut cur = last;
        for _ in 0..k {
            let (next_h, logits) = mtp.step(
                &self.backend,
                &mut self.scratch,
                &self.embd,
                &self.output,
                &h,
                cur,
                self.cfg.n_vocab,
                self.cfg.rms_eps,
            )?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            out.push(next);
            h = next_h;
            cur = next;
        }
        Ok(())
    }

    pub fn cfg(&self) -> &GeneralMoeConfig {
        &self.cfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn new_state(&self) -> GeneralMoeGpuState {
        let kv = (0..self.cfg.n_layer)
            .map(|_| match self.cfg.attention {
                AttentionKind::Gqa {
                    n_head_kv,
                    head_dim,
                    ..
                } => {
                    let row = n_head_kv * head_dim;
                    LayerKv::Gqa {
                        k: vec![0f32; self.ctx * row],
                        v: vec![0f32; self.ctx * row],
                    }
                }
                AttentionKind::Mla {
                    kv_lora_rank,
                    qk_rope_head_dim,
                    ..
                } => {
                    let row = kv_lora_rank + qk_rope_head_dim;
                    LayerKv::Mla {
                        latent: vec![0f32; self.ctx * row],
                    }
                }
            })
            .collect();
        GeneralMoeGpuState {
            pos: 0,
            max_ctx: self.ctx,
            kv,
            last_hidden: Vec::new(),
        }
    }

    pub fn forward(
        &mut self,
        st: &mut GeneralMoeGpuState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, &[], want_logits, false)
    }

    pub fn forward_with_media(
        &mut self,
        st: &mut GeneralMoeGpuState,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, media, want_logits, false)
    }

    pub fn verify(
        &mut self,
        st: &mut GeneralMoeGpuState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        Ok(self
            .forward_inner(st, tokens, &[], true, true)?
            .unwrap_or_default())
    }

    fn forward_inner(
        &mut self,
        st: &mut GeneralMoeGpuState,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
        want_logits: bool,
        all_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(None);
        }
        if st.pos + t > st.max_ctx {
            return Err(UniversalError::ContextFull {
                pos: st.pos,
                add: t,
                max_ctx: st.max_ctx,
            });
        }
        let e = self.cfg.n_embd;
        let nh = self.cfg.n_head;

        let mut x = vec![0f32; t * e];
        self.scratch
            .embed(&self.backend, &self.embd, tokens, &mut x)?;
        for (m, dst_row, src_row, rows) in crate::qwen4exp::media::overlaps(media, st.pos, t) {
            x[dst_row * e..(dst_row + rows) * e]
                .copy_from_slice(&m.embeds[src_row * e..(src_row + rows) * e]);
        }
        let mrope = crate::qwen4exp::media::rope_positions(media, st.pos, t);
        let mrope_sec = self.cfg.mrope_sections.unwrap_or_else(|| {
            let half = self.cfg.rope_dims / 2;
            let s = half / 3;
            [half - 2 * s, s, s]
        });
        let mut h = vec![0f32; t * e];
        let mut o = vec![0f32; t * e];

        for il in 0..self.cfg.n_layer {
            let l = &self.layers[il];
            rms_norm_rows(&x, Some(&l.attn_norm), self.cfg.rms_eps, &mut h, e);

            match (&l.attn, &mut st.kv[il], &self.cfg.attention) {
                (
                    AttnWeights::Gqa(a),
                    LayerKv::Gqa { k: kc, v: vc },
                    &AttentionKind::Gqa {
                        n_head_kv: nkv,
                        head_dim: hdk,
                        sliding_window,
                        ..
                    },
                ) => {
                    let q_dim = nh * hdk;
                    let kv_dim = nkv * hdk;
                    let scale = 1.0 / (hdk as f32).sqrt();
                    let mut q = vec![0f32; t * q_dim];
                    let mut k = vec![0f32; t * kv_dim];
                    let mut v = vec![0f32; t * kv_dim];
                    let mut attn = vec![0f32; t * q_dim];
                    self.scratch.matmul(&self.backend, &a.wq, &h, &mut q, t)?;
                    self.scratch.matmul(&self.backend, &a.wk, &h, &mut k, t)?;
                    self.scratch.matmul(&self.backend, &a.wv, &h, &mut v, t)?;
                    if let Some(qn) = &a.q_norm {
                        rms_norm_inplace(&mut q, Some(qn), self.cfg.rms_eps, hdk);
                    }
                    if let Some(kn) = &a.k_norm {
                        rms_norm_inplace(&mut k, Some(kn), self.cfg.rms_eps, hdk);
                    }
                    for tok in 0..t {
                        let pos = st.pos + tok;
                        let qt = &mut q[tok * q_dim..(tok + 1) * q_dim];
                        let kt = &mut k[tok * kv_dim..(tok + 1) * kv_dim];
                        let vt = &v[tok * kv_dim..(tok + 1) * kv_dim];
                        if let Some(pos4) = &mrope {
                            let thw = [pos4[4 * tok], pos4[4 * tok + 1], pos4[4 * tok + 2]];
                            super::apply_mrope_neox(
                                qt,
                                nh,
                                hdk,
                                self.cfg.rope_dims,
                                thw,
                                mrope_sec,
                                self.cfg.rope_freq_base,
                                None,
                                false,
                            );
                            super::apply_mrope_neox(
                                kt,
                                nkv,
                                hdk,
                                self.cfg.rope_dims,
                                thw,
                                mrope_sec,
                                self.cfg.rope_freq_base,
                                None,
                                false,
                            );
                        } else {
                            apply_rope(
                                qt,
                                nh,
                                hdk,
                                self.cfg.rope_dims,
                                pos as f32,
                                self.cfg.rope_freq_base,
                                None,
                                self.cfg.rope_neox,
                            );
                            apply_rope(
                                kt,
                                nkv,
                                hdk,
                                self.cfg.rope_dims,
                                pos as f32,
                                self.cfg.rope_freq_base,
                                None,
                                self.cfg.rope_neox,
                            );
                        }
                        kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(kt);
                        vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(vt);
                        gqa_attend(
                            qt,
                            kc,
                            vc,
                            &mut attn[tok * q_dim..(tok + 1) * q_dim],
                            pos,
                            nh,
                            nkv,
                            hdk,
                            scale,
                            sliding_window,
                        );
                    }
                    self.scratch
                        .matmul(&self.backend, &a.wo, &attn, &mut o, t)?;
                }
                (
                    AttnWeights::Mla(a),
                    LayerKv::Mla { latent },
                    &AttentionKind::Mla {
                        q_lora_rank,
                        kv_lora_rank: kv_lora,
                        qk_nope_head_dim: nope_d,
                        qk_rope_head_dim: rope_d,
                        v_head_dim: hdv,
                    },
                ) => {
                    let hdk = nope_d + rope_d;
                    let q_dim = nh * hdk;
                    let scale = 1.0 / (hdk as f32).sqrt();
                    let lat_row = kv_lora + rope_d;

                    let mut q = vec![0f32; t * q_dim];
                    if let (Some(wqa), Some(wn), Some(wqb)) = (&a.wq_a, &a.wq_a_norm, &a.wq_b) {
                        let mut qa = vec![0f32; t * q_lora_rank];
                        self.scratch.matmul(&self.backend, wqa, &h, &mut qa, t)?;
                        rms_norm_inplace(&mut qa, Some(wn), self.cfg.rms_eps, q_lora_rank);
                        self.scratch.matmul(&self.backend, wqb, &qa, &mut q, t)?;
                    } else if let Some(wq) = &a.wq {
                        self.scratch.matmul(&self.backend, wq, &h, &mut q, t)?;
                    }

                    let mut kva = vec![0f32; t * lat_row];
                    self.scratch
                        .matmul(&self.backend, &a.wkv_a, &h, &mut kva, t)?;

                    for tok in 0..t {
                        let pos = st.pos + tok;
                        let dst = &mut latent[pos * lat_row..(pos + 1) * lat_row];
                        let src = &kva[tok * lat_row..(tok + 1) * lat_row];
                        rms_norm_rows(
                            &src[..kv_lora],
                            Some(&a.wkv_a_norm),
                            self.cfg.rms_eps,
                            &mut dst[..kv_lora],
                            kv_lora,
                        );
                        dst[kv_lora..].copy_from_slice(&src[kv_lora..]);
                        apply_rope(
                            &mut dst[kv_lora..],
                            1,
                            rope_d,
                            rope_d,
                            pos as f32,
                            self.cfg.rope_freq_base,
                            None,
                            self.cfg.rope_neox,
                        );
                        for hd_i in 0..nh {
                            let qh =
                                &mut q[tok * q_dim + hd_i * hdk..tok * q_dim + (hd_i + 1) * hdk];
                            apply_rope(
                                &mut qh[nope_d..],
                                1,
                                rope_d,
                                rope_d,
                                pos as f32,
                                self.cfg.rope_freq_base,
                                None,
                                self.cfg.rope_neox,
                            );
                        }
                    }

                    let n_kv_tot = st.pos + t;
                    let mut c_kv = vec![0f32; n_kv_tot * kv_lora];
                    for p in 0..n_kv_tot {
                        c_kv[p * kv_lora..(p + 1) * kv_lora]
                            .copy_from_slice(&latent[p * lat_row..p * lat_row + kv_lora]);
                    }
                    let kv_b_out = nh * (nope_d + hdv);
                    let mut kv_exp = vec![0f32; n_kv_tot * kv_b_out];
                    self.scratch
                        .matmul(&self.backend, &a.wkv_b, &c_kv, &mut kv_exp, n_kv_tot)?;

                    let mut attn = vec![0f32; t * nh * hdv];
                    for tok in 0..t {
                        let pos = st.pos + tok;
                        let mut scores = vec![0f32; pos + 1];
                        for head in 0..nh {
                            let qh = &q[tok * q_dim + head * hdk..tok * q_dim + (head + 1) * hdk];
                            let mut max_s = f32::NEG_INFINITY;
                            for p in 0..=pos {
                                let k_nope = &kv_exp[p * kv_b_out + head * (nope_d + hdv)
                                    ..p * kv_b_out + head * (nope_d + hdv) + nope_d];
                                let k_rope = &latent[p * lat_row + kv_lora..p * lat_row + lat_row];
                                let mut dot = 0.0f32;
                                for i in 0..nope_d {
                                    dot += qh[i] * k_nope[i];
                                }
                                for i in 0..rope_d {
                                    dot += qh[nope_d + i] * k_rope[i];
                                }
                                let sc = dot * scale;
                                scores[p] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum = 0.0f32;
                            for sc in &mut scores {
                                *sc = (*sc - max_s).exp();
                                sum += *sc;
                            }
                            let inv = 1.0 / sum.max(1e-20);
                            let oh = &mut attn
                                [tok * nh * hdv + head * hdv..tok * nh * hdv + (head + 1) * hdv];
                            for (p, &sc) in scores.iter().enumerate() {
                                let w = sc * inv;
                                let vp = &kv_exp[p * kv_b_out + head * (nope_d + hdv) + nope_d
                                    ..p * kv_b_out + (head + 1) * (nope_d + hdv)];
                                for i in 0..hdv {
                                    oh[i] += w * vp[i];
                                }
                            }
                        }
                    }
                    self.scratch
                        .matmul(&self.backend, &a.wo, &attn, &mut o, t)?;
                }
                _ => unreachable!("KV state matches attention kind"),
            }
            axpy(1.0, &o, &mut x);

            rms_norm_rows(&x, Some(&l.ffn_norm), self.cfg.rms_eps, &mut h, e);
            match &l.ffn {
                FfnWeights::Dense(d) => {
                    let mut g = vec![0f32; t * d.n_ff];
                    let mut u = vec![0f32; t * d.n_ff];
                    self.scratch
                        .matmul(&self.backend, &d.wgate, &h, &mut g, t)?;
                    self.scratch.matmul(&self.backend, &d.wup, &h, &mut u, t)?;
                    swiglu_inplace(&mut g, &u);
                    self.scratch
                        .matmul(&self.backend, &d.wdown, &g, &mut o, t)?;
                    axpy(1.0, &o, &mut x);
                }
                FfnWeights::NativeMoe(moe) => {
                    let moe_dims = MoeDims {
                        n_expert: self.cfg.n_expert,
                        n_used: self.cfg.n_expert_used,
                    };
                    self.scratch
                        .moe_ffn(&self.backend, &moe_dims, moe, &h, &mut o, t)?;
                    axpy(1.0, &o, &mut x);
                }
                FfnWeights::Moe(moe) => {
                    let mut r_logits = vec![0f32; t * self.cfg.n_expert];
                    self.scratch
                        .matmul(&self.backend, &moe.gate_inp, &h, &mut r_logits, t)?;
                    o.fill(0.0);
                    let ff_e = self.cfg.n_ff_expert;
                    let mut g_buf = vec![0f32; ff_e];
                    let mut u_buf = vec![0f32; ff_e];
                    let mut e_out = vec![0f32; e];
                    for tok in 0..t {
                        let chosen = route_experts(
                            &r_logits[tok * self.cfg.n_expert..(tok + 1) * self.cfg.n_expert],
                            moe.exp_probs_b.as_deref(),
                            self.cfg.router,
                            self.cfg.n_expert_used,
                        );
                        let ht = &h[tok * e..(tok + 1) * e];
                        let ot = &mut o[tok * e..(tok + 1) * e];
                        for (exp_id, weight) in chosen {
                            self.scratch.matmul(
                                &self.backend,
                                &moe.gate_exps[exp_id],
                                ht,
                                &mut g_buf,
                                1,
                            )?;
                            self.scratch.matmul(
                                &self.backend,
                                &moe.up_exps[exp_id],
                                ht,
                                &mut u_buf,
                                1,
                            )?;
                            swiglu_inplace(&mut g_buf, &u_buf);
                            self.scratch.matmul(
                                &self.backend,
                                &moe.down_exps[exp_id],
                                &g_buf,
                                &mut e_out,
                                1,
                            )?;
                            axpy(weight, &e_out, ot);
                        }
                    }
                    if let Some(sh) = &moe.shared {
                        let mut g = vec![0f32; t * sh.n_ff];
                        let mut u = vec![0f32; t * sh.n_ff];
                        let mut so = vec![0f32; t * e];
                        self.scratch
                            .matmul(&self.backend, &sh.wgate, &h, &mut g, t)?;
                        self.scratch.matmul(&self.backend, &sh.wup, &h, &mut u, t)?;
                        swiglu_inplace(&mut g, &u);
                        self.scratch
                            .matmul(&self.backend, &sh.wdown, &g, &mut so, t)?;
                        axpy(1.0, &so, &mut o);
                    }
                    axpy(1.0, &o, &mut x);
                }
            }
            if let Some(cv) = &self.control_vector {
                cv.apply_host(il, &mut x);
            }
            if let Some(cap) = &mut self.capture_last {
                cap.push(x[(t - 1) * e..t * e].to_vec());
            }
        }

        st.pos += t;
        if self.mtp.is_some() {
            st.last_hidden.clear();
            st.last_hidden.extend_from_slice(&x[(t - 1) * e..t * e]);
        }
        if !want_logits {
            return Ok(None);
        }
        if all_logits {
            let mut normed = vec![0f32; t * e];
            rms_norm_rows(
                &x,
                Some(&self.output_norm),
                self.cfg.rms_eps,
                &mut normed,
                e,
            );
            let mut logits = vec![0f32; t * self.cfg.n_vocab];
            self.scratch
                .matmul(&self.backend, &self.output, &normed, &mut logits, t)?;
            return Ok(Some(logits));
        }
        let mut last = vec![0f32; e];
        rms_norm_rows(
            &x[(t - 1) * e..t * e],
            Some(&self.output_norm),
            self.cfg.rms_eps,
            &mut last,
            e,
        );
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.scratch
            .matmul(&self.backend, &self.output, &last, &mut logits, 1)?;
        Ok(Some(logits))
    }
}

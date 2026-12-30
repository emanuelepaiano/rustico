//! Universal GPU/CPU engine for Liquid AI `lfm2` and `lfm2moe` (LFM2 / LFM2.5).
//!
//! Reference: `llama.cpp/src/models/lfm2.cpp`, `lfm2moe.cpp`, `lfm-base.cpp`.

use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgufModel;

use crate::lfm2::{Lfm2Config, Lfm2Gating};
use crate::moe_arch::RouterKind;

use super::{
    DeviceScratch, UniversalError, apply_rope, axpy, gqa_attend, load_expert_matrices,
    load_f32_opt, load_f32_tensor, load_matrix, rms_norm_inplace, rms_norm_rows, route_experts,
    swiglu_inplace,
};

struct ShortConvWeights<'m, B: Backend + 'm> {
    in_proj: B::Matrix<'m>,
    conv: Vec<f32>, // [shortconv_l_cache, n_embd] (ggml layout: l_cache contiguous per channel)
    out_proj: B::Matrix<'m>,
}

struct GqaWeights<'m, B: Backend + 'm> {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: B::Matrix<'m>,
    wk: B::Matrix<'m>,
    wv: B::Matrix<'m>,
    wo: B::Matrix<'m>,
}

enum MixerWeights<'m, B: Backend + 'm> {
    ShortConv(ShortConvWeights<'m, B>),
    Gqa(Box<GqaWeights<'m, B>>),
}

struct DenseFfn<'m, B: Backend + 'm> {
    wgate: B::Matrix<'m>,
    wup: B::Matrix<'m>,
    wdown: B::Matrix<'m>,
}

struct MoeFfn<'m, B: Backend + 'm> {
    gate_inp: B::Matrix<'m>,
    exp_probs_b: Option<Vec<f32>>,
    gate_exps: Vec<B::Matrix<'m>>,
    up_exps: Vec<B::Matrix<'m>>,
    down_exps: Vec<B::Matrix<'m>>,
}

enum FfnWeights<'m, B: Backend + 'm> {
    Dense(DenseFfn<'m, B>),
    Moe(Box<MoeFfn<'m, B>>),
}

struct Layer<'m, B: Backend + 'm> {
    attn_norm: Vec<f32>,
    mixer: MixerWeights<'m, B>,
    ffn_norm: Vec<f32>,
    ffn: FfnWeights<'m, B>,
}

#[derive(Clone)]
enum LayerState {
    /// `[n_embd * (l_cache - 1)]`, `(l_cache - 1)` contiguous per channel.
    ShortConv(Vec<f32>),
    /// Full GQA KV cache `[max_ctx * n_head_kv * head_dim]`.
    Gqa { k: Vec<f32>, v: Vec<f32> },
}

/// Per-sequence state for [`Lfm2Gpu`] (cheap to clone for checkpoint/rewind).
#[derive(Clone)]
pub struct Lfm2State {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<LayerState>,
}

impl Lfm2State {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for l in &mut self.layers {
            if let LayerState::ShortConv(buf) = l {
                buf.fill(0.0);
            }
        }
    }
}

pub struct Lfm2Gpu<'m, B: Backend + 'm> {
    backend: B,
    cfg: Lfm2Config,
    ctx: usize,
    embd: B::Embedding<'m>,
    layers: Vec<Layer<'m, B>>,
    output_norm: Vec<f32>,
    output: B::Matrix<'m>,
    control_vector: Option<crate::ControlVector>,
    capture_last: Option<Vec<Vec<f32>>>,
    scratch: DeviceScratch<B>,
}

impl<'m, B: Backend + 'm> Lfm2Gpu<'m, B> {
    pub fn new(
        backend: B,
        cfg: Lfm2Config,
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
        let output_norm = load_f32_tensor(m, &cfg.output_norm_name)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let attn_norm = load_f32_tensor(m, &format!("blk.{i}.attn_norm.weight"))?;
            let mixer = if cfg.is_shortconv(i) {
                MixerWeights::ShortConv(ShortConvWeights {
                    in_proj: load_matrix(
                        &backend,
                        m,
                        &format!("blk.{i}.shortconv.in_proj.weight"),
                    )?
                    .0,
                    conv: load_f32_tensor(m, &format!("blk.{i}.shortconv.conv.weight"))?,
                    out_proj: load_matrix(
                        &backend,
                        m,
                        &format!("blk.{i}.shortconv.out_proj.weight"),
                    )?
                    .0,
                })
            } else {
                MixerWeights::Gqa(Box::new(GqaWeights {
                    q_norm: load_f32_tensor(m, &format!("blk.{i}.attn_q_norm.weight"))?,
                    k_norm: load_f32_tensor(m, &format!("blk.{i}.attn_k_norm.weight"))?,
                    wq: load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0,
                    wk: load_matrix(&backend, m, &format!("blk.{i}.attn_k.weight"))?.0,
                    wv: load_matrix(&backend, m, &format!("blk.{i}.attn_v.weight"))?.0,
                    wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                }))
            };
            let ffn_norm = load_f32_tensor(m, &format!("blk.{i}.ffn_norm.weight"))?;
            let ffn = if cfg.is_moe_layer(i) {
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
                }))
            } else {
                FfnWeights::Dense(DenseFfn {
                    wgate: load_matrix(&backend, m, &format!("blk.{i}.ffn_gate.weight"))?.0,
                    wup: load_matrix(&backend, m, &format!("blk.{i}.ffn_up.weight"))?.0,
                    wdown: load_matrix(&backend, m, &format!("blk.{i}.ffn_down.weight"))?.0,
                })
            };
            layers.push(Layer {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }

        let max_w = (3 * cfg.n_embd)
            .max(cfg.n_ff)
            .max(cfg.n_ff_exp)
            .max(cfg.n_head * cfg.head_dim)
            .max(cfg.n_vocab);
        let scratch = DeviceScratch::new(&backend, max_w, max_w)?;

        Ok(Self {
            backend,
            cfg,
            ctx,
            embd,
            layers,
            output_norm,
            output,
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

    pub fn cfg(&self) -> &Lfm2Config {
        &self.cfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn new_state(&self) -> Lfm2State {
        let d_conv = self.cfg.shortconv_l_cache - 1;
        let layers = (0..self.cfg.n_layer)
            .map(|il| {
                if self.cfg.is_shortconv(il) {
                    LayerState::ShortConv(vec![0f32; self.cfg.n_embd * d_conv])
                } else {
                    let row = self.cfg.n_head_kv[il] * self.cfg.head_dim;
                    LayerState::Gqa {
                        k: vec![0f32; self.ctx * row],
                        v: vec![0f32; self.ctx * row],
                    }
                }
            })
            .collect();
        Lfm2State {
            pos: 0,
            max_ctx: self.ctx,
            layers,
        }
    }

    pub fn forward(
        &mut self,
        st: &mut Lfm2State,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, &[], want_logits, false)
    }

    pub fn forward_with_media(
        &mut self,
        st: &mut Lfm2State,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, media, want_logits, false)
    }

    pub fn verify(
        &mut self,
        st: &mut Lfm2State,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        Ok(self
            .forward_inner(st, tokens, &[], true, true)?
            .unwrap_or_default())
    }

    fn forward_inner(
        &mut self,
        st: &mut Lfm2State,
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
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let l_cache = self.cfg.shortconv_l_cache;
        let d_conv = l_cache - 1;

        let mut x = vec![0f32; t * e];
        self.scratch
            .embed(&self.backend, &self.embd, tokens, &mut x)?;
        for (m, dst_row, src_row, rows) in crate::qwen4exp::media::overlaps(media, st.pos, t) {
            x[dst_row * e..(dst_row + rows) * e]
                .copy_from_slice(&m.embeds[src_row * e..(src_row + rows) * e]);
        }
        let mut h = vec![0f32; t * e];
        let mut o = vec![0f32; t * e];

        let router_kind = match self.cfg.expert_gating {
            Lfm2Gating::Softmax => RouterKind::Softmax {
                norm_topk_prob: true,
            },
            Lfm2Gating::Sigmoid => RouterKind::Sigmoid {
                n_group: 1,
                topk_group: 1,
                scale: self.cfg.expert_weights_scale,
            },
        };

        for il in 0..self.cfg.n_layer {
            let l = &self.layers[il];
            rms_norm_rows(&x, Some(&l.attn_norm), self.cfg.rms_eps, &mut h, e);

            match (&l.mixer, &mut st.layers[il]) {
                (MixerWeights::ShortConv(sc), LayerState::ShortConv(conv_state)) => {
                    let mut bcx = vec![0f32; t * 3 * e];
                    self.scratch
                        .matmul(&self.backend, &sc.in_proj, &h, &mut bcx, t)?;
                    let mut y = vec![0f32; t * e];
                    for tok in 0..t {
                        let row = &bcx[tok * 3 * e..(tok + 1) * 3 * e];
                        let b = &row[0..e];
                        let c = &row[e..2 * e];
                        let xv = &row[2 * e..3 * e];
                        let yt = &mut y[tok * e..(tok + 1) * e];
                        for ch in 0..e {
                            let bx = b[ch] * xv[ch];
                            let st_ch = &mut conv_state[ch * d_conv..(ch + 1) * d_conv];
                            let w_ch = &sc.conv[ch * l_cache..(ch + 1) * l_cache];
                            let mut acc = 0.0f32;
                            for k in 0..d_conv {
                                acc += st_ch[k] * w_ch[k];
                            }
                            acc += bx * w_ch[d_conv];
                            if d_conv > 1 {
                                st_ch.copy_within(1..d_conv, 0);
                            }
                            st_ch[d_conv - 1] = bx;
                            yt[ch] = c[ch] * acc;
                        }
                    }
                    self.scratch
                        .matmul(&self.backend, &sc.out_proj, &y, &mut o, t)?;
                }
                (MixerWeights::Gqa(a), LayerState::Gqa { k: kc, v: vc }) => {
                    let nkv = self.cfg.n_head_kv[il];
                    let kv_dim = nkv * hd;
                    let mut q = vec![0f32; t * q_dim];
                    let mut k = vec![0f32; t * kv_dim];
                    let mut v = vec![0f32; t * kv_dim];
                    let mut attn = vec![0f32; t * q_dim];
                    self.scratch.matmul(&self.backend, &a.wq, &h, &mut q, t)?;
                    self.scratch.matmul(&self.backend, &a.wk, &h, &mut k, t)?;
                    self.scratch.matmul(&self.backend, &a.wv, &h, &mut v, t)?;
                    rms_norm_inplace(&mut q, Some(&a.q_norm), self.cfg.rms_eps, hd);
                    rms_norm_inplace(&mut k, Some(&a.k_norm), self.cfg.rms_eps, hd);
                    for tok in 0..t {
                        let pos = st.pos + tok;
                        let qt = &mut q[tok * q_dim..(tok + 1) * q_dim];
                        let kt = &mut k[tok * kv_dim..(tok + 1) * kv_dim];
                        let vt = &v[tok * kv_dim..(tok + 1) * kv_dim];
                        apply_rope(
                            qt,
                            nh,
                            hd,
                            hd,
                            pos as f32,
                            self.cfg.rope_freq_base,
                            None,
                            true,
                        );
                        apply_rope(
                            kt,
                            nkv,
                            hd,
                            hd,
                            pos as f32,
                            self.cfg.rope_freq_base,
                            None,
                            true,
                        );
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
                            hd,
                            scale,
                            self.cfg.sliding_window,
                        );
                    }
                    self.scratch
                        .matmul(&self.backend, &a.wo, &attn, &mut o, t)?;
                }
                _ => unreachable!("LFM2 layer state matches mixer kind"),
            }
            axpy(1.0, &o, &mut x);

            rms_norm_rows(&x, Some(&l.ffn_norm), self.cfg.rms_eps, &mut h, e);
            match &l.ffn {
                FfnWeights::Dense(d) => {
                    let ff = self.cfg.n_ff;
                    let mut g = vec![0f32; t * ff];
                    let mut u = vec![0f32; t * ff];
                    self.scratch
                        .matmul(&self.backend, &d.wgate, &h, &mut g, t)?;
                    self.scratch.matmul(&self.backend, &d.wup, &h, &mut u, t)?;
                    swiglu_inplace(&mut g, &u);
                    self.scratch
                        .matmul(&self.backend, &d.wdown, &g, &mut o, t)?;
                    axpy(1.0, &o, &mut x);
                }
                FfnWeights::Moe(moe) => {
                    let mut r_logits = vec![0f32; t * self.cfg.n_expert];
                    self.scratch
                        .matmul(&self.backend, &moe.gate_inp, &h, &mut r_logits, t)?;
                    o.fill(0.0);
                    let ff_e = self.cfg.n_ff_exp;
                    let mut g_buf = vec![0f32; ff_e];
                    let mut u_buf = vec![0f32; ff_e];
                    let mut e_out = vec![0f32; e];
                    for tok in 0..t {
                        let chosen = route_experts(
                            &r_logits[tok * self.cfg.n_expert..(tok + 1) * self.cfg.n_expert],
                            moe.exp_probs_b.as_deref(),
                            router_kind,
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

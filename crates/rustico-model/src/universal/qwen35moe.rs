//! Universal GPU/CPU engine for `qwen35moe` (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, 122B-A10B).
//!
//! Uses [`Backend::prepare_moe`] + [`Backend::moe_ffn`] natively on the GPU (DPAS/XMX on SYCL
//! B60, MMQ + VRAM expert cache on CUDA RTX 3060, Vulkan) whenever split expert tensors are
//! present, with automatic fallback for fused `ffn_gate_up_exps` GGUFs.

use rustico_backend::blocks::{MoeDims, MoeViews, SharedExpertViews};
use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgufModel;

use crate::moe_arch::RouterKind;
use crate::qwen35moe::Qwen35MoeConfig;

use super::{
    DeviceScratch, UniversalError, apply_rope, axpy, gqa_attend, load_expert_matrices,
    load_f32_tensor, load_matrix, rms_norm_inplace, rms_norm_rows, route_experts, sigmoid, silu,
    swiglu_inplace,
};

struct DeltaNetWeights<'m, B: Backend + 'm> {
    wqkv: B::Matrix<'m>,
    wgate: B::Matrix<'m>,
    wbeta: B::Matrix<'m>,
    walpha: B::Matrix<'m>,
    conv1d: Vec<f32>, // [d_conv, conv_dim]
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: B::Matrix<'m>,
}

struct GatedGqaWeights<'m, B: Backend + 'm> {
    wq: B::Matrix<'m>, // [n_embd, n_head * head_dim * 2] (interleaved [q_h, gate_h] per head)
    wk: B::Matrix<'m>,
    wv: B::Matrix<'m>,
    wo: B::Matrix<'m>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum MixerWeights<'m, B: Backend + 'm> {
    DeltaNet(Box<DeltaNetWeights<'m, B>>),
    Gqa(Box<GatedGqaWeights<'m, B>>),
}

enum MoeBackend<'m, B: Backend + 'm> {
    /// Fast path: native GPU `Backend::moe_ffn` (DPAS/XMX on B60, MMQ + expert cache on CUDA).
    Native(B::Moe<'m>),
    /// Fallback for GGUFs with fused `ffn_gate_up_exps`.
    Fused {
        gate_inp: B::Matrix<'m>,
        gate_up_exps: Vec<B::Matrix<'m>>,
        down_exps: Vec<B::Matrix<'m>>,
        shexp_gate_inp: Vec<f32>,
        shexp_gate: B::Matrix<'m>,
        shexp_up: B::Matrix<'m>,
        shexp_down: B::Matrix<'m>,
    },
}

struct Layer<'m, B: Backend + 'm> {
    attn_norm: Vec<f32>,
    mixer: MixerWeights<'m, B>,
    post_attn_norm: Vec<f32>,
    moe: MoeBackend<'m, B>,
}

#[derive(Clone)]
enum LayerState {
    DeltaNet {
        /// `[conv_dim * (d_conv - 1)]`, `(d_conv - 1)` contiguous per channel.
        conv: Vec<f32>,
        /// `[n_v_heads * head_k_dim * head_v_dim]` recurrent state matrix `S[h][k][v]`.
        ssm: Vec<f32>,
    },
    Gqa {
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

#[derive(Clone)]
pub struct Qwen35MoeState {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<LayerState>,
    last_hidden: Vec<f32>,
}

impl Qwen35MoeState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for l in &mut self.layers {
            if let LayerState::DeltaNet { conv, ssm } = l {
                conv.fill(0.0);
                ssm.fill(0.0);
            }
        }
    }
}

pub struct Qwen35MoeGpu<'m, B: Backend + 'm> {
    backend: B,
    cfg: Qwen35MoeConfig,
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

impl<'m, B: Backend + 'm> Qwen35MoeGpu<'m, B> {
    pub fn new(
        backend: B,
        cfg: Qwen35MoeConfig,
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

        let moe_dims = MoeDims {
            n_expert: cfg.n_expert,
            n_used: cfg.n_expert_used,
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (i, &is_recr) in cfg.is_recr.iter().enumerate().take(cfg.n_layer) {
            let attn_norm = load_f32_tensor(m, &format!("blk.{i}.attn_norm.weight"))?;
            let post_attn_norm =
                load_f32_tensor(m, &format!("blk.{i}.post_attention_norm.weight"))?;
            let mixer = if is_recr {
                MixerWeights::DeltaNet(Box::new(DeltaNetWeights {
                    wqkv: load_matrix(&backend, m, &format!("blk.{i}.attn_qkv.weight"))?.0,
                    wgate: load_matrix(&backend, m, &format!("blk.{i}.attn_gate.weight"))?.0,
                    wbeta: load_matrix(&backend, m, &format!("blk.{i}.ssm_beta.weight"))?.0,
                    walpha: load_matrix(&backend, m, &format!("blk.{i}.ssm_alpha.weight"))?.0,
                    conv1d: load_f32_tensor(m, &format!("blk.{i}.ssm_conv1d.weight"))?,
                    dt_bias: load_f32_tensor(m, &format!("blk.{i}.ssm_dt.bias"))?,
                    ssm_a: load_f32_tensor(m, &format!("blk.{i}.ssm_a"))?,
                    ssm_norm: load_f32_tensor(m, &format!("blk.{i}.ssm_norm.weight"))?,
                    ssm_out: load_matrix(&backend, m, &format!("blk.{i}.ssm_out.weight"))?.0,
                }))
            } else {
                MixerWeights::Gqa(Box::new(GatedGqaWeights {
                    wq: load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0,
                    wk: load_matrix(&backend, m, &format!("blk.{i}.attn_k.weight"))?.0,
                    wv: load_matrix(&backend, m, &format!("blk.{i}.attn_v.weight"))?.0,
                    wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                    q_norm: load_f32_tensor(m, &format!("blk.{i}.attn_q_norm.weight"))?,
                    k_norm: load_f32_tensor(m, &format!("blk.{i}.attn_k_norm.weight"))?,
                }))
            };

            let moe = if m.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
                && m.tensor(&format!("blk.{i}.ffn_up_exps.weight")).is_some()
            {
                let views = MoeViews {
                    router: QTensor::from_model(m, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                    up: QTensor::from_model(m, &format!("blk.{i}.ffn_up_exps.weight"))?,
                    gate: QTensor::from_model(m, &format!("blk.{i}.ffn_gate_exps.weight"))?,
                    down: QTensor::from_model(m, &format!("blk.{i}.ffn_down_exps.weight"))?,
                    shared: Some(SharedExpertViews {
                        up: QTensor::from_model(m, &format!("blk.{i}.ffn_up_shexp.weight"))?,
                        gate: QTensor::from_model(m, &format!("blk.{i}.ffn_gate_shexp.weight"))?,
                        down: QTensor::from_model(m, &format!("blk.{i}.ffn_down_shexp.weight"))?,
                        gate_inp: QTensor::from_model(
                            m,
                            &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                        )?,
                    }),
                };
                MoeBackend::Native(
                    backend
                        .prepare_moe(&moe_dims, &views)
                        .map_err(UniversalError::Backend)?,
                )
            } else {
                MoeBackend::Fused {
                    gate_inp: load_matrix(&backend, m, &format!("blk.{i}.ffn_gate_inp.weight"))?.0,
                    gate_up_exps: load_expert_matrices(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_gate_up_exps.weight"),
                    )?
                    .0,
                    down_exps: load_expert_matrices(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_down_exps.weight"),
                    )?
                    .0,
                    shexp_gate_inp: load_f32_tensor(
                        m,
                        &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                    )?,
                    shexp_gate: load_matrix(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_gate_shexp.weight"),
                    )?
                    .0,
                    shexp_up: load_matrix(&backend, m, &format!("blk.{i}.ffn_up_shexp.weight"))?.0,
                    shexp_down: load_matrix(
                        &backend,
                        m,
                        &format!("blk.{i}.ffn_down_shexp.weight"),
                    )?
                    .0,
                }
            };

            layers.push(Layer {
                attn_norm,
                mixer,
                post_attn_norm,
                moe,
            });
        }

        let conv_dim = 2 * cfg.ssm_n_group * cfg.ssm_d_state + cfg.ssm_d_inner;
        let max_w = cfg
            .n_embd
            .max(conv_dim)
            .max(2 * cfg.n_head * cfg.head_dim)
            .max(2 * cfg.n_ff_exp)
            .max(cfg.n_ff_shexp)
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
        st: &Qwen35MoeState,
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

    pub fn cfg(&self) -> &Qwen35MoeConfig {
        &self.cfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn new_state(&self) -> Qwen35MoeState {
        let d_conv = self.cfg.ssm_d_conv.saturating_sub(1);
        let key_dim = self.cfg.ssm_n_group * self.cfg.ssm_d_state;
        let val_dim = self.cfg.ssm_d_inner;
        let conv_dim = 2 * key_dim + val_dim;
        let head_k = self.cfg.ssm_d_state;
        let head_v = val_dim / self.cfg.ssm_dt_rank.max(1);
        let kv_row = self.cfg.n_head_kv * self.cfg.head_dim;

        let layers = (0..self.cfg.n_layer)
            .map(|il| {
                if self.cfg.is_recr[il] {
                    LayerState::DeltaNet {
                        conv: vec![0f32; conv_dim * d_conv],
                        ssm: vec![0f32; self.cfg.ssm_dt_rank * head_k * head_v],
                    }
                } else {
                    LayerState::Gqa {
                        k: vec![0f32; self.ctx * kv_row],
                        v: vec![0f32; self.ctx * kv_row],
                    }
                }
            })
            .collect();
        Qwen35MoeState {
            pos: 0,
            max_ctx: self.ctx,
            layers,
            last_hidden: Vec::new(),
        }
    }

    pub fn forward(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, &[], want_logits, false)
    }

    pub fn forward_with_media(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, media, want_logits, false)
    }

    pub fn verify(
        &mut self,
        st: &mut Qwen35MoeState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        Ok(self
            .forward_inner(st, tokens, &[], true, true)?
            .unwrap_or_default())
    }

    fn forward_inner(
        &mut self,
        st: &mut Qwen35MoeState,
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
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let moe_dims = MoeDims {
            n_expert: self.cfg.n_expert,
            n_used: self.cfg.n_expert_used,
        };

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

            match (&l.mixer, &mut st.layers[il]) {
                (MixerWeights::DeltaNet(dn), LayerState::DeltaNet { conv, ssm }) => {
                    let nk = self.cfg.ssm_n_group;
                    let nv = self.cfg.ssm_dt_rank;
                    let hk = self.cfg.ssm_d_state;
                    let hv = self.cfg.ssm_d_inner / nv.max(1);
                    let key_dim = nk * hk;
                    let val_dim = self.cfg.ssm_d_inner;
                    let conv_dim = 2 * key_dim + val_dim;
                    let k_conv = self.cfg.ssm_d_conv;
                    let d_conv = k_conv - 1;
                    let group = (nv / nk.max(1)).max(1);
                    let q_scale = 1.0 / (hk as f32).sqrt();

                    let mut qkv = vec![0f32; t * conv_dim];
                    let mut z = vec![0f32; t * val_dim];
                    let mut beta = vec![0f32; t * nv];
                    let mut alpha = vec![0f32; t * nv];
                    self.scratch
                        .matmul(&self.backend, &dn.wqkv, &h, &mut qkv, t)?;
                    self.scratch
                        .matmul(&self.backend, &dn.wgate, &h, &mut z, t)?;
                    self.scratch
                        .matmul(&self.backend, &dn.wbeta, &h, &mut beta, t)?;
                    self.scratch
                        .matmul(&self.backend, &dn.walpha, &h, &mut alpha, t)?;

                    let mut y = vec![0f32; t * val_dim];
                    let mut c_out = vec![0f32; conv_dim];
                    let mut q_normed = vec![0f32; key_dim];
                    let mut k_normed = vec![0f32; key_dim];

                    for tok in 0..t {
                        // 1. Causal depthwise conv1d + SiLU
                        let row = &qkv[tok * conv_dim..(tok + 1) * conv_dim];
                        for ch in 0..conv_dim {
                            let st_ch = &mut conv[ch * d_conv..(ch + 1) * d_conv];
                            let w_ch = &dn.conv1d[ch * k_conv..(ch + 1) * k_conv];
                            let mut acc = 0.0f32;
                            for j in 0..d_conv {
                                acc += st_ch[j] * w_ch[j];
                            }
                            acc += row[ch] * w_ch[d_conv];
                            if d_conv > 1 {
                                st_ch.copy_within(1..d_conv, 0);
                            }
                            if d_conv > 0 {
                                st_ch[d_conv - 1] = row[ch];
                            }
                            c_out[ch] = silu(acc);
                        }
                        // 2. L2-normalize Q and K per head
                        for h_i in 0..nk {
                            let qs = &c_out[h_i * hk..(h_i + 1) * hk];
                            let ks = &c_out[key_dim + h_i * hk..key_dim + (h_i + 1) * hk];
                            let q_inv = l2_inv(qs, self.cfg.rms_eps);
                            let k_inv = l2_inv(ks, self.cfg.rms_eps);
                            for i in 0..hk {
                                q_normed[h_i * hk + i] = qs[i] * q_inv * q_scale;
                                k_normed[h_i * hk + i] = ks[i] * k_inv;
                            }
                        }
                        // 3. Delta Rule recurrence per value head
                        let v_slice = &c_out[2 * key_dim..conv_dim];
                        let z_tok = &z[tok * val_dim..(tok + 1) * val_dim];
                        let y_tok = &mut y[tok * val_dim..(tok + 1) * val_dim];
                        for vh in 0..nv {
                            let kh = vh / group;
                            let qh = &q_normed[kh * hk..(kh + 1) * hk];
                            let khv = &k_normed[kh * hk..(kh + 1) * hk];
                            let vhv = &v_slice[vh * hv..(vh + 1) * hv];

                            let b_val = sigmoid(beta[tok * nv + vh]);
                            let a_in = alpha[tok * nv + vh] + dn.dt_bias[vh];
                            let sp = if a_in > 20.0 {
                                a_in
                            } else {
                                (1.0 + a_in.exp()).ln()
                            };
                            let decay = (sp * dn.ssm_a[vh]).exp();

                            let s_mat = &mut ssm[vh * hk * hv..(vh + 1) * hk * hv];
                            // Decay state and compute S^T k -> [hv]
                            let mut sk = vec![0f32; hv];
                            for ki in 0..hk {
                                let k_val = khv[ki];
                                let s_row = &mut s_mat[ki * hv..(ki + 1) * hv];
                                for vi in 0..hv {
                                    s_row[vi] *= decay;
                                    sk[vi] += s_row[vi] * k_val;
                                }
                            }
                            // Update S += k ⊗ (beta * (v - S^T k)) and read out y = S^T q
                            let yh = &mut y_tok[vh * hv..(vh + 1) * hv];
                            yh.fill(0.0);
                            for ki in 0..hk {
                                let k_val = khv[ki];
                                let q_val = qh[ki];
                                let s_row = &mut s_mat[ki * hv..(ki + 1) * hv];
                                for vi in 0..hv {
                                    let delta = b_val * (vhv[vi] - sk[vi]);
                                    s_row[vi] += k_val * delta;
                                    yh[vi] += s_row[vi] * q_val;
                                }
                            }
                            // 4. Gated RMSNorm: rms_norm(yh, ssm_norm) * silu(zh)
                            rms_norm_inplace(yh, Some(&dn.ssm_norm), self.cfg.rms_eps, hv);
                            let zh = &z_tok[vh * hv..(vh + 1) * hv];
                            for vi in 0..hv {
                                yh[vi] *= silu(zh[vi]);
                            }
                        }
                    }

                    self.scratch
                        .matmul(&self.backend, &dn.ssm_out, &y, &mut o, t)?;
                }
                (MixerWeights::Gqa(a), LayerState::Gqa { k: kc, v: vc }) => {
                    let q_dim = nh * hd;
                    let kv_dim = nkv * hd;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut q_full = vec![0f32; t * 2 * q_dim];
                    let mut k = vec![0f32; t * kv_dim];
                    let mut v = vec![0f32; t * kv_dim];
                    self.scratch
                        .matmul(&self.backend, &a.wq, &h, &mut q_full, t)?;
                    self.scratch.matmul(&self.backend, &a.wk, &h, &mut k, t)?;
                    self.scratch.matmul(&self.backend, &a.wv, &h, &mut v, t)?;

                    // Split per-head interleaved [q_h (hd), gate_h (hd)]
                    let mut q = vec![0f32; t * q_dim];
                    let mut gate = vec![0f32; t * q_dim];
                    for tok in 0..t {
                        for head in 0..nh {
                            let src = tok * 2 * q_dim + head * 2 * hd;
                            let dst = tok * q_dim + head * hd;
                            q[dst..dst + hd].copy_from_slice(&q_full[src..src + hd]);
                            gate[dst..dst + hd].copy_from_slice(&q_full[src + hd..src + 2 * hd]);
                        }
                    }
                    rms_norm_inplace(&mut q, Some(&a.q_norm), self.cfg.rms_eps, hd);
                    rms_norm_inplace(&mut k, Some(&a.k_norm), self.cfg.rms_eps, hd);

                    let mut attn = vec![0f32; t * q_dim];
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
                                hd,
                                self.cfg.rope_dims,
                                thw,
                                mrope_sec,
                                self.cfg.rope_freq_base,
                                None,
                                true,
                            );
                            super::apply_mrope_neox(
                                kt,
                                nkv,
                                hd,
                                self.cfg.rope_dims,
                                thw,
                                mrope_sec,
                                self.cfg.rope_freq_base,
                                None,
                                true,
                            );
                        } else {
                            apply_rope(
                                qt,
                                nh,
                                hd,
                                self.cfg.rope_dims,
                                pos as f32,
                                self.cfg.rope_freq_base,
                                None,
                                true,
                            );
                            apply_rope(
                                kt,
                                nkv,
                                hd,
                                self.cfg.rope_dims,
                                pos as f32,
                                self.cfg.rope_freq_base,
                                None,
                                true,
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
                            hd,
                            scale,
                            None,
                        );
                    }
                    for (av, &gv) in attn.iter_mut().zip(&gate) {
                        *av *= sigmoid(gv);
                    }
                    self.scratch
                        .matmul(&self.backend, &a.wo, &attn, &mut o, t)?;
                }
                _ => unreachable!("qwen35moe layer state matches mixer kind"),
            }
            axpy(1.0, &o, &mut x);

            rms_norm_rows(&x, Some(&l.post_attn_norm), self.cfg.rms_eps, &mut h, e);
            match &l.moe {
                MoeBackend::Native(moe) => {
                    self.scratch
                        .moe_ffn(&self.backend, &moe_dims, moe, &h, &mut o, t)?;
                }
                MoeBackend::Fused {
                    gate_inp,
                    gate_up_exps,
                    down_exps,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                } => {
                    let mut r_logits = vec![0f32; t * self.cfg.n_expert];
                    self.scratch
                        .matmul(&self.backend, gate_inp, &h, &mut r_logits, t)?;
                    o.fill(0.0);
                    let ff_e = self.cfg.n_ff_exp;
                    let mut gu_buf = vec![0f32; 2 * ff_e];
                    let mut act_buf = vec![0f32; ff_e];
                    let mut e_out = vec![0f32; e];
                    let router_kind = RouterKind::Softmax {
                        norm_topk_prob: true,
                    };
                    for tok in 0..t {
                        let chosen = route_experts(
                            &r_logits[tok * self.cfg.n_expert..(tok + 1) * self.cfg.n_expert],
                            None,
                            router_kind,
                            self.cfg.n_expert_used,
                        );
                        let ht = &h[tok * e..(tok + 1) * e];
                        let ot = &mut o[tok * e..(tok + 1) * e];
                        for (exp_id, weight) in chosen {
                            self.scratch.matmul(
                                &self.backend,
                                &gate_up_exps[exp_id],
                                ht,
                                &mut gu_buf,
                                1,
                            )?;
                            for j in 0..ff_e {
                                act_buf[j] = silu(gu_buf[j]) * gu_buf[ff_e + j];
                            }
                            self.scratch.matmul(
                                &self.backend,
                                &down_exps[exp_id],
                                &act_buf,
                                &mut e_out,
                                1,
                            )?;
                            axpy(weight, &e_out, ot);
                        }
                    }
                    // Shared expert with scalar sigmoid gate
                    let ff_s = self.cfg.n_ff_shexp;
                    let mut sg = vec![0f32; t * ff_s];
                    let mut su = vec![0f32; t * ff_s];
                    let mut so = vec![0f32; t * e];
                    self.scratch
                        .matmul(&self.backend, shexp_gate, &h, &mut sg, t)?;
                    self.scratch
                        .matmul(&self.backend, shexp_up, &h, &mut su, t)?;
                    swiglu_inplace(&mut sg, &su);
                    self.scratch
                        .matmul(&self.backend, shexp_down, &sg, &mut so, t)?;
                    for tok in 0..t {
                        let ht = &h[tok * e..(tok + 1) * e];
                        let mut dot = 0.0f32;
                        for j in 0..e {
                            dot += ht[j] * shexp_gate_inp[j];
                        }
                        let g = sigmoid(dot);
                        axpy(
                            g,
                            &so[tok * e..(tok + 1) * e],
                            &mut o[tok * e..(tok + 1) * e],
                        );
                    }
                }
            }
            axpy(1.0, &o, &mut x);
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

#[inline]
fn l2_inv(x: &[f32], eps: f32) -> f32 {
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    (1.0 / (ss + eps as f64).sqrt()) as f32
}

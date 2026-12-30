//! Universal GPU/CPU engine for Thinking Machines Lab `inkling2` and `inkling2_loop`.
//!
//! Faithfully implements `llama.cpp/src/models/inkling2.cpp` and `inkling2-loop.cpp`:
//! - Looped core layers (`core_start..core_end` × `n_passes`) with per-slot KV and conv state
//! - Attention Residuals over depth (`mix`) and cross-pass `control` gates (`down`/`gain`/`forget`)
//! - Static + input-dependent dynamic short convolutions (`attn_k/v_conv`, `attn_k/v_conv_proj`,
//!   `attn_post_conv`, `ffn_post_conv`)
//! - Relative-position bias attention with per-query sinks, L2 clipping, and log-scaled `tau`
//! - MoE with fused `ffn_gate_up_exps`, `SiTU` activation, and sigmoid routing
//! - Final logit softcapping and unpadded vocabulary slicing

use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgufModel;

use crate::inkling2::Inkling2Config;
use crate::moe_arch::RouterKind;

use super::{
    DeviceScratch, UniversalError, axpy, load_expert_matrices, load_f32_opt, load_f32_tensor,
    load_matrix, rms_norm_inplace, rms_norm_rows, route_experts, sigmoid, situ,
};

struct LoopLayerWeights<'m, B: Backend + 'm> {
    /// `[4 * n_embd]` (4 queries: Q, K, V, FFN).
    msg_query: Vec<f32>,
    ctrl_down: [B::Matrix<'m>; 4],
    ctrl_gain: [B::Matrix<'m>; 4],
    ctrl_forget: [B::Matrix<'m>; 4],
}

enum InklingMoe<'m, B: Backend + 'm> {
    /// Fast path: single contiguous VRAM bank + GPU `matvec_ids` + `situ_split` + `moe_combine`.
    Fused(B::FusedMoe<'m>),
    /// Fallback: per-expert `B::Matrix` slices.
    Split {
        gate_up_exps: Vec<B::Matrix<'m>>,
        down_exps: Vec<B::Matrix<'m>>,
    },
}

struct PhysLayer<'m, B: Backend + 'm> {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    // Norms
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    // Attention projections
    wq: B::Matrix<'m>,
    wk: B::Matrix<'m>,
    wv: B::Matrix<'m>,
    wo: B::Matrix<'m>,
    wgate: B::Matrix<'m>,
    q_clip: Vec<f32>,
    sink_proj: B::Matrix<'m>,
    attn_rel: B::Matrix<'m>,
    /// `[n_relative, extent]` (ggml order: `n_relative` contiguous per distance `0..extent`).
    attn_rel_bias: Vec<f32>,
    rel_extent: usize,
    rel_clip: Vec<f32>,
    // Short convolutions
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    k_conv_proj: Option<B::Matrix<'m>>,
    v_conv_proj: Option<B::Matrix<'m>>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    // Block attention residual queries
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    // MoE
    ffn_norm: Vec<f32>,
    ffn_gate_inp: B::Matrix<'m>,
    ffn_exp_probs_b: Option<Vec<f32>>,
    moe: InklingMoe<'m, B>,
}

#[derive(Clone)]
struct SlotState {
    k: Vec<f32>,
    v: Vec<f32>,
    /// 4 causal conv histories: K, V, attn_post, ffn_post.
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
    conv_attn: Vec<f32>,
    conv_ffn: Vec<f32>,
}

/// Per-sequence state for [`Inkling2Gpu`] (allocated per cache slot `0..n_slots`).
#[derive(Clone)]
pub struct Inkling2State {
    pub pos: usize,
    pub max_ctx: usize,
    slots: Vec<SlotState>,
}

impl Inkling2State {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for s in &mut self.slots {
            s.conv_k.fill(0.0);
            s.conv_v.fill(0.0);
            s.conv_attn.fill(0.0);
            s.conv_ffn.fill(0.0);
        }
    }
}

pub struct Inkling2Gpu<'m, B: Backend + 'm> {
    backend: B,
    cfg: Inkling2Config,
    ctx: usize,
    embd: B::Embedding<'m>,
    tok_norm: Vec<f32>,
    layers: Vec<PhysLayer<'m, B>>,
    loop_layers: Vec<LoopLayerWeights<'m, B>>,
    output_res_query: Vec<f32>,
    output_norm: Vec<f32>,
    output: B::Matrix<'m>,
    scratch: DeviceScratch<B>,
    control_vector: Option<crate::ControlVector>,
    capture_last: Option<Vec<Vec<f32>>>,
}

impl<'m, B: Backend + 'm> Inkling2Gpu<'m, B> {
    pub fn new(
        backend: B,
        cfg: Inkling2Config,
        m: &'m GgufModel,
        ctx: usize,
    ) -> Result<Self, UniversalError<B::Error>> {
        let embd_qt = QTensor::from_model(m, "token_embd.weight")?;
        let embd = backend
            .prepare_embedding(&embd_qt)
            .map_err(UniversalError::Backend)?;
        let tok_norm = load_f32_tensor(m, "token_embd_norm.weight")?;
        let output_res_query = load_f32_tensor(m, "output_res_query.weight")?;
        let output_norm = load_f32_tensor(m, "output_norm.weight")?;
        let output = load_matrix(&backend, m, "output.weight")?.0;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        let mut max_w = (2 * cfg.n_embd).max(cfg.n_vocab_padded);
        for i in 0..cfg.n_phys {
            let is_swa = cfg.is_swa[i];
            let n_head = cfg.n_head[i];
            let n_head_kv = cfg.n_head_kv[i];
            let n_ff_exp = cfg.n_ff_exp[i];
            let rel_extent = if is_swa {
                cfg.n_swa
            } else {
                cfg.n_relative_extent
            };
            max_w = max_w
                .max(n_head * cfg.head_dim)
                .max(2 * n_ff_exp)
                .max(n_head * cfg.n_relative);

            layers.push(PhysLayer {
                is_swa,
                n_head,
                n_head_kv,
                n_expert_used: cfg.n_expert_used[i],
                n_ff_exp,
                attn_norm: if is_swa {
                    Some(load_f32_tensor(m, &format!("blk.{i}.attn_norm.weight"))?)
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(load_f32_tensor(
                        m,
                        &format!("blk.{i}.attn_q_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(load_f32_tensor(
                        m,
                        &format!("blk.{i}.attn_k_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(load_f32_tensor(
                        m,
                        &format!("blk.{i}.attn_v_inp_norm.weight"),
                    )?)
                } else {
                    None
                },
                wq: load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0,
                wk: load_matrix(&backend, m, &format!("blk.{i}.attn_k.weight"))?.0,
                wv: load_matrix(&backend, m, &format!("blk.{i}.attn_v.weight"))?.0,
                wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                wgate: load_matrix(&backend, m, &format!("blk.{i}.attn_gate.weight"))?.0,
                q_clip: load_f32_tensor(m, &format!("blk.{i}.attn_q_clip.weight"))?,
                sink_proj: load_matrix(&backend, m, &format!("blk.{i}.attn_sink_proj.weight"))?.0,
                attn_rel: load_matrix(&backend, m, &format!("blk.{i}.attn_rel.weight"))?.0,
                attn_rel_bias: load_f32_tensor(m, &format!("blk.{i}.attn_rel_bias.weight"))?,
                rel_extent,
                rel_clip: load_f32_tensor(m, &format!("blk.{i}.attn_rel_clip.weight"))?,
                k_conv: load_f32_tensor(m, &format!("blk.{i}.attn_k_conv.weight"))?,
                v_conv: load_f32_tensor(m, &format!("blk.{i}.attn_v_conv.weight"))?,
                k_conv_proj: if !is_swa {
                    Some(load_matrix(&backend, m, &format!("blk.{i}.attn_k_conv_proj.weight"))?.0)
                } else {
                    None
                },
                v_conv_proj: if !is_swa {
                    Some(load_matrix(&backend, m, &format!("blk.{i}.attn_v_conv_proj.weight"))?.0)
                } else {
                    None
                },
                attn_post_conv: load_f32_tensor(m, &format!("blk.{i}.attn_post_conv.weight"))?,
                ffn_post_conv: load_f32_tensor(m, &format!("blk.{i}.ffn_post_conv.weight"))?,
                attn_res_query: if i > 0 {
                    Some(load_f32_tensor(
                        m,
                        &format!("blk.{i}.attn_res_query.weight"),
                    )?)
                } else {
                    None
                },
                ffn_res_query: load_f32_tensor(m, &format!("blk.{i}.ffn_res_query.weight"))?,
                ffn_norm: load_f32_tensor(m, &format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate_inp: load_matrix(&backend, m, &format!("blk.{i}.ffn_gate_inp.weight"))?.0,
                ffn_exp_probs_b: load_f32_opt(m, &format!("blk.{i}.exp_probs_b.bias"))?
                    .or(load_f32_opt(m, &format!("blk.{i}.ffn_exp_probs_b.bias"))?),
                moe: {
                    let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
                    let dn_name = format!("blk.{i}.ffn_down_exps.weight");
                    let gu_qt = QTensor::from_model(m, &gu_name)?;
                    let dn_qt = QTensor::from_model(m, &dn_name)?;
                    if let Some(fused) = backend
                        .prepare_fused_moe(&gu_qt, &dn_qt)
                        .map_err(UniversalError::Backend)?
                    {
                        InklingMoe::Fused(fused)
                    } else {
                        InklingMoe::Split {
                            gate_up_exps: load_expert_matrices(&backend, m, &gu_name)?.0,
                            down_exps: load_expert_matrices(&backend, m, &dn_name)?.0,
                        }
                    }
                },
            });
        }

        let mut loop_layers = Vec::new();
        if cfg.is_loop {
            let legacy_res = if cfg.legacy_loop {
                Some(load_f32_tensor(m, "loop_res_query.weight")?)
            } else {
                None
            };
            let legacy_kv = if cfg.legacy_loop {
                Some(load_f32_tensor(m, "loop_kv_res_query.weight")?)
            } else {
                None
            };
            let names = if cfg.legacy_loop {
                ["attn", "k", "v", "mlp"]
            } else {
                ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"]
            };
            let e = cfg.n_embd;
            for (idx, il) in (cfg.core_start..cfg.core_end).enumerate() {
                let msg_query = if cfg.legacy_loop {
                    let lr = legacy_res.as_ref().unwrap();
                    let lk = legacy_kv.as_ref().unwrap();
                    let mut q = Vec::with_capacity(4 * e);
                    q.extend_from_slice(&lr[(2 * idx) * e..(2 * idx + 1) * e]);
                    q.extend_from_slice(&lk[(2 * idx) * e..(2 * idx + 2) * e]);
                    q.extend_from_slice(&lr[(2 * idx + 1) * e..(2 * idx + 2) * e]);
                    q
                } else {
                    load_f32_tensor(m, &format!("blk.{il}.loop_msg_query.weight"))?
                };
                let ctrl_down = [
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_down.weight", names[0]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_down.weight", names[1]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_down.weight", names[2]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_down.weight", names[3]),
                    )?
                    .0,
                ];
                let ctrl_gain = [
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_gain.weight", names[0]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_gain.weight", names[1]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_gain.weight", names[2]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_gain.weight", names[3]),
                    )?
                    .0,
                ];
                let ctrl_forget = [
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[0]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[1]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[2]),
                    )?
                    .0,
                    load_matrix(
                        &backend,
                        m,
                        &format!("blk.{il}.loop_{}_forget.weight", names[3]),
                    )?
                    .0,
                ];
                loop_layers.push(LoopLayerWeights {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        let scratch = DeviceScratch::new(&backend, max_w, max_w)?;

        Ok(Self {
            backend,
            cfg,
            ctx,
            embd,
            tok_norm,
            layers,
            loop_layers,
            output_res_query,
            output_norm,
            output,
            scratch,
            control_vector: None,
            capture_last: None,
        })
    }

    pub fn cfg(&self) -> &Inkling2Config {
        &self.cfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn new_state(&self) -> Inkling2State {
        let d_conv = self.cfg.shortconv_l_cache - 1;
        let e = self.cfg.n_embd;
        let slots = (0..self.cfg.n_slots)
            .map(|slot| {
                let p = self.cfg.layer_phys(slot);
                let kv_row = self.cfg.n_head_kv[p] * self.cfg.head_dim;
                SlotState {
                    k: vec![0f32; self.ctx * kv_row],
                    v: vec![0f32; self.ctx * kv_row],
                    conv_k: vec![0f32; kv_row * d_conv],
                    conv_v: vec![0f32; kv_row * d_conv],
                    conv_attn: vec![0f32; e * d_conv],
                    conv_ffn: vec![0f32; e * d_conv],
                }
            })
            .collect();
        Inkling2State {
            pos: 0,
            max_ctx: self.ctx,
            slots,
        }
    }

    pub fn set_control_vector(&mut self, cv: crate::ControlVector) {
        self.control_vector = Some(cv);
    }

    pub fn begin_capture(&mut self) {
        self.capture_last = Some(Vec::with_capacity(self.cfg.n_slots));
    }

    pub fn take_capture(&mut self) -> Vec<Vec<f32>> {
        self.capture_last.take().unwrap_or_default()
    }

    pub fn forward(
        &mut self,
        st: &mut Inkling2State,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_inner(st, tokens, want_logits, false)
    }

    pub fn verify(
        &mut self,
        st: &mut Inkling2State,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        Ok(self
            .forward_inner(st, tokens, true, true)?
            .unwrap_or_default())
    }

    pub fn forward_embeddings(
        &mut self,
        st: &mut Inkling2State,
        embeds: &[f32],
        apply_tok_norm: bool,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        let e = self.cfg.n_embd;
        if embeds.is_empty() {
            return Ok(None);
        }
        if embeds.len() % e != 0 {
            return Err(UniversalError::Invalid(format!(
                "embeddings length {} is not a multiple of n_embd {e}",
                embeds.len()
            )));
        }
        let t = embeds.len() / e;
        if st.pos + t > st.max_ctx {
            return Err(UniversalError::ContextFull {
                pos: st.pos,
                add: t,
                max_ctx: st.max_ctx,
            });
        }
        let mut cur = embeds.to_vec();
        if apply_tok_norm {
            rms_norm_inplace(&mut cur, Some(&self.tok_norm), self.cfg.rms_eps, e);
        }
        self.forward_loaded(st, cur, t, want_logits, false)
    }

    fn forward_inner(
        &mut self,
        st: &mut Inkling2State,
        tokens: &[u32],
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
        let mut cur = vec![0f32; t * e];
        self.scratch
            .embed(&self.backend, &self.embd, tokens, &mut cur)?;
        rms_norm_inplace(&mut cur, Some(&self.tok_norm), self.cfg.rms_eps, e);
        self.forward_loaded(st, cur, t, want_logits, all_logits)
    }

    fn forward_loaded(
        &mut self,
        st: &mut Inkling2State,
        mut cur: Vec<f32>,
        t: usize,
        want_logits: bool,
        all_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        let e = self.cfg.n_embd;

        let tau: Vec<f32> = (0..t)
            .map(|tok| {
                let p = (st.pos + tok + 1) as f32 / self.cfg.log_scale_floor as f32;
                1.0 + self.cfg.log_scale_alpha * p.max(1.0).ln()
            })
            .collect();

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        if !self.cfg.is_loop {
            for il in 0..self.cfg.n_phys {
                cur = self.run_layer(il, il, &cur, &mut blocks, None, None, &tau, st, t)?;
            }
        } else {
            let start = self.cfg.core_start;
            let end = self.cfg.core_end;
            for il in 0..start {
                cur = self.run_layer(il, il, &cur, &mut blocks, None, None, &tau, st, t)?;
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            for pass in 0..self.cfg.n_passes {
                let (bank, bank_out) = if pass > 0 {
                    let b = blocks[prelude_blocks.len() + 1..].to_vec();
                    let bo = cur;
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                    (b, Some(bo))
                } else {
                    (Vec::new(), None)
                };
                for ip in start..end {
                    let il = if pass == 0 {
                        ip
                    } else {
                        self.cfg.n_phys + (pass - 1) * (end - start) + (ip - start)
                    };
                    if pass == 0 {
                        cur = self.run_layer(il, ip, &cur, &mut blocks, None, None, &tau, st, t)?;
                    } else {
                        let loop_idx = ip - start;
                        let msgs = depth_mix(
                            &bank,
                            bank_out.as_ref().unwrap(),
                            &self.loop_layers[loop_idx].msg_query,
                            4,
                            t,
                            e,
                        );
                        cur = self.run_layer(
                            il,
                            ip,
                            &cur,
                            &mut blocks,
                            Some(&msgs),
                            Some(loop_idx),
                            &tau,
                            st,
                            t,
                        )?;
                    }
                }
            }
            for il in end..self.cfg.n_phys {
                cur = self.run_layer(il, il, &cur, &mut blocks, None, None, &tau, st, t)?;
            }
        }

        st.pos += t;
        if !want_logits {
            return Ok(None);
        }

        let mixed = depth_mix(&blocks, &cur, &self.output_res_query, 1, t, e);
        if all_logits {
            let mut normed = vec![0f32; t * e];
            rms_norm_rows(
                &mixed,
                Some(&self.output_norm),
                self.cfg.rms_eps,
                &mut normed,
                e,
            );
            let n_pad = self.cfg.n_vocab_padded;
            let n_out = self.cfg.n_vocab_unpadded;
            let mut raw = vec![0f32; t * n_pad];
            self.scratch
                .matmul(&self.backend, &self.output, &normed, &mut raw, t)?;
            let mut out = Vec::with_capacity(t * n_out);
            for r in 0..t {
                let row = &raw[r * n_pad..r * n_pad + n_out];
                if self.cfg.final_logit_softcapping != 0.0 {
                    let cap = self.cfg.final_logit_softcapping;
                    out.extend(row.iter().map(|&v| cap * (v / cap).tanh()));
                } else {
                    out.extend_from_slice(row);
                }
            }
            return Ok(Some(out));
        }
        let mut last = vec![0f32; e];
        rms_norm_rows(
            &mixed[(t - 1) * e..t * e],
            Some(&self.output_norm),
            self.cfg.rms_eps,
            &mut last,
            e,
        );
        let mut logits = vec![0f32; self.cfg.n_vocab_padded];
        self.scratch
            .matmul(&self.backend, &self.output, &last, &mut logits, 1)?;
        if self.cfg.final_logit_softcapping != 0.0 {
            let cap = self.cfg.final_logit_softcapping;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        logits.truncate(self.cfg.n_vocab_unpadded);
        Ok(Some(logits))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        slot: usize,
        ip: usize,
        cur_in: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[f32]>,
        loop_idx: Option<usize>,
        tau: &[f32],
        st: &mut Inkling2State,
        t: usize,
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        let e = self.cfg.n_embd;
        let hd = self.cfg.head_dim;
        let n_conv = self.cfg.shortconv_l_cache;
        let n_rel = self.cfg.n_relative;
        let is_swa = self.layers[ip].is_swa;
        let nh = self.layers[ip].n_head;
        let nkv = self.layers[ip].n_head_kv;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        // Attention inputs: 1 query for SWA, 3 queries (Q, K, V) for full attention.
        let mut inputs: [Vec<f32>; 3] = if let Some(q) = &self.layers[ip].attn_res_query {
            if is_swa {
                let m = depth_mix(blocks, cur_in, q, 1, t, e);
                [m.clone(), m.clone(), m]
            } else {
                let m = depth_mix(blocks, cur_in, q, 3, t, e);
                [
                    extract_query(&m, 0, 3, t, e),
                    extract_query(&m, 1, 3, t, e),
                    extract_query(&m, 2, 3, t, e),
                ]
            }
        } else {
            [cur_in.to_vec(), cur_in.to_vec(), cur_in.to_vec()]
        };

        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            self.apply_control_qkv(&mut inputs, msgs, li, t)?;
        }

        if is_swa {
            let wn = self.layers[ip].attn_norm.as_deref();
            if messages.is_some() {
                for inp in &mut inputs {
                    rms_norm_inplace(inp, wn, self.cfg.rms_eps, e);
                }
            } else {
                rms_norm_inplace(&mut inputs[0], wn, self.cfg.rms_eps, e);
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
        } else {
            rms_norm_inplace(
                &mut inputs[0],
                self.layers[ip].attn_q_inp_norm.as_deref(),
                self.cfg.rms_eps,
                e,
            );
            rms_norm_inplace(
                &mut inputs[1],
                self.layers[ip].attn_k_inp_norm.as_deref(),
                self.cfg.rms_eps,
                e,
            );
            rms_norm_inplace(
                &mut inputs[2],
                self.layers[ip].attn_v_inp_norm.as_deref(),
                self.cfg.rms_eps,
                e,
            );
        }

        // Self-attention projections — batched on GPU to minimize host↔device syncs.
        let mut q = vec![0f32; t * q_dim];
        let mut k = vec![0f32; t * kv_dim];
        let mut v = vec![0f32; t * kv_dim];
        let mut rel = vec![0f32; t * nh * n_rel];
        let mut sinks = vec![0f32; t * nh];
        let mut gate = vec![0f32; t * q_dim];

        let mut k_dyn: Option<Vec<f32>> = None;
        let mut v_dyn: Option<Vec<f32>> = None;
        if is_swa && messages.is_none() {
            // All 6 projections share `inputs[0]`: 1 upload, 6 back-to-back GPU matmuls.
            self.scratch.matmul_shared_in(
                &self.backend,
                &inputs[0],
                &mut [
                    (&self.layers[ip].wq, &mut q),
                    (&self.layers[ip].wk, &mut k),
                    (&self.layers[ip].wv, &mut v),
                    (&self.layers[ip].attn_rel, &mut rel),
                    (&self.layers[ip].sink_proj, &mut sinks),
                    (&self.layers[ip].wgate, &mut gate),
                ],
                t,
            )?;
        } else if let (Some(kp), Some(vp)) =
            (&self.layers[ip].k_conv_proj, &self.layers[ip].v_conv_proj)
        {
            // Full-attention layer: pack all 8 projections into 1 GPU batch + 1 D2H download.
            let mut kb = vec![0f32; t * n_conv * nkv];
            let mut vb = vec![0f32; t * n_conv * nkv];
            self.scratch.matmul_batch(
                &self.backend,
                &mut [
                    (&self.layers[ip].wq, &inputs[0], &mut q),
                    (&self.layers[ip].attn_rel, &inputs[0], &mut rel),
                    (&self.layers[ip].sink_proj, &inputs[0], &mut sinks),
                    (&self.layers[ip].wgate, &inputs[0], &mut gate),
                    (&self.layers[ip].wk, &inputs[1], &mut k),
                    (kp, &inputs[1], &mut kb),
                    (&self.layers[ip].wv, &inputs[2], &mut v),
                    (vp, &inputs[2], &mut vb),
                ],
                t,
            )?;
            k_dyn = Some(kb);
            v_dyn = Some(vb);
        } else {
            // SWA layer with distinct Q/K/V inputs (loop passes 1..): all 6 in 1 GPU batch.
            self.scratch.matmul_batch(
                &self.backend,
                &mut [
                    (&self.layers[ip].wq, &inputs[0], &mut q),
                    (&self.layers[ip].attn_rel, &inputs[0], &mut rel),
                    (&self.layers[ip].sink_proj, &inputs[0], &mut sinks),
                    (&self.layers[ip].wgate, &inputs[0], &mut gate),
                    (&self.layers[ip].wk, &inputs[1], &mut k),
                    (&self.layers[ip].wv, &inputs[2], &mut v),
                ],
                t,
            )?;
        }

        k = shortconv_residual(
            &k,
            &self.layers[ip].k_conv,
            k_dyn.as_deref(),
            &mut st.slots[slot].conv_k,
            kv_dim,
            nkv,
            n_conv,
            t,
        );
        v = shortconv_residual(
            &v,
            &self.layers[ip].v_conv,
            v_dyn.as_deref(),
            &mut st.slots[slot].conv_v,
            kv_dim,
            nkv,
            n_conv,
            t,
        );

        clip_l2_rows(
            &mut q,
            Some(&self.layers[ip].q_clip),
            self.cfg.qk_clip,
            hd,
            nh,
            t,
        );
        clip_l2_rows(&mut k, None, self.cfg.qk_clip, hd, nkv, t);
        rms_norm_inplace(&mut v, None, self.cfg.rms_eps, hd);
        clip_l2_rows(
            &mut rel,
            Some(&self.layers[ip].rel_clip),
            self.cfg.relative_clip,
            n_rel,
            nh,
            t,
        );

        if !is_swa {
            for (tok, &tv) in tau.iter().enumerate() {
                for x in &mut q[tok * q_dim..(tok + 1) * q_dim] {
                    *x *= tv;
                }
                for x in &mut rel[tok * nh * n_rel..(tok + 1) * nh * n_rel] {
                    *x *= tv;
                }
            }
        }

        // Relative-bias attention with per-query sinks
        let mut attn = vec![0f32; t * q_dim];
        let slot_st = &mut st.slots[slot];
        let kc = &mut slot_st.k;
        let vc = &mut slot_st.v;
        let group = (nh / nkv.max(1)).max(1);
        let rel_bias = &self.layers[ip].attn_rel_bias;
        let extent = self.layers[ip].rel_extent;
        let swa_win = if is_swa { Some(self.cfg.n_swa) } else { None };

        for tok in 0..t {
            let pos = st.pos + tok;
            kc[pos * kv_dim..(pos + 1) * kv_dim]
                .copy_from_slice(&k[tok * kv_dim..(tok + 1) * kv_dim]);
            vc[pos * kv_dim..(pos + 1) * kv_dim]
                .copy_from_slice(&v[tok * kv_dim..(tok + 1) * kv_dim]);
            let start = match swa_win {
                Some(w) if pos + 1 > w => pos + 1 - w,
                _ => 0,
            };
            let len = pos + 1 - start;
            let mut scores = vec![0f32; len];
            for h in 0..nh {
                let kh = h / group;
                let qh = &q[tok * q_dim + h * hd..tok * q_dim + (h + 1) * hd];
                let rh = &rel[tok * nh * n_rel + h * n_rel..tok * nh * n_rel + (h + 1) * n_rel];
                let sink = sinks[tok * nh + h];
                let mut max_s = sink;
                for (idx, p) in (start..=pos).enumerate() {
                    let kp = &kc[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += qh[i] * kp[i];
                    }
                    let dist = pos - p;
                    let rb = if dist < extent {
                        let row = &rel_bias[dist * n_rel..(dist + 1) * n_rel];
                        let mut b = 0.0f32;
                        for i in 0..n_rel {
                            b += rh[i] * row[i];
                        }
                        b
                    } else {
                        0.0
                    };
                    let sc = dot * scale + rb;
                    scores[idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum = (sink - max_s).exp();
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum += *sc;
                }
                let inv = 1.0 / sum.max(1e-20);
                let oh = &mut attn[tok * q_dim + h * hd..tok * q_dim + (h + 1) * hd];
                for (idx, p) in (start..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let vp = &vc[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    for i in 0..hd {
                        oh[i] += w * vp[i];
                    }
                }
            }
        }

        // Output gate + wo + attn_post_conv
        for (a, &g) in attn.iter_mut().zip(&gate) {
            *a *= sigmoid(g);
        }
        let mut attn_out = vec![0f32; t * e];
        self.scratch
            .matmul(&self.backend, &self.layers[ip].wo, &attn, &mut attn_out, t)?;
        attn_out = shortconv_residual(
            &attn_out,
            &self.layers[ip].attn_post_conv,
            None,
            &mut st.slots[slot].conv_attn,
            e,
            1,
            n_conv,
            t,
        );

        let ffn_inp = if ip % self.cfg.attn_res_block_size == 0 {
            blocks.push(cur_in.to_vec());
            attn_out
        } else {
            let mut sum = cur_in.to_vec();
            axpy(1.0, &attn_out, &mut sum);
            sum
        };

        // MoE with depth mix + optional loop control + SiTU
        let mut ffn_cur = depth_mix(blocks, &ffn_inp, &self.layers[ip].ffn_res_query, 1, t, e);
        if let (Some(msgs), Some(li)) = (messages, loop_idx) {
            let msg = extract_query(msgs, 3, 4, t, e);
            ffn_cur = self.apply_control(&ffn_cur, &msg, li, 3, t)?;
        }
        rms_norm_inplace(
            &mut ffn_cur,
            Some(&self.layers[ip].ffn_norm),
            self.cfg.rms_eps,
            e,
        );

        let mut r_logits = vec![0f32; t * self.cfg.n_expert];
        self.scratch.matmul(
            &self.backend,
            &self.layers[ip].ffn_gate_inp,
            &ffn_cur,
            &mut r_logits,
            t,
        )?;
        let router_kind = RouterKind::Sigmoid {
            n_group: 1,
            topk_group: 1,
            scale: self.cfg.expert_weights_scale,
        };
        let ff_e = self.layers[ip].n_ff_exp;
        let k_used = self.layers[ip].n_expert_used;
        let mut moe_out = vec![0f32; t * e];
        match &self.layers[ip].moe {
            InklingMoe::Fused(fused) => {
                let mut ids = Vec::with_capacity(t * k_used);
                let mut wts = Vec::with_capacity(t * k_used);
                for tok in 0..t {
                    let chosen = route_experts(
                        &r_logits[tok * self.cfg.n_expert..(tok + 1) * self.cfg.n_expert],
                        self.layers[ip].ffn_exp_probs_b.as_deref(),
                        router_kind,
                        k_used,
                    );
                    for (exp_id, weight) in chosen {
                        ids.push(exp_id as u32);
                        wts.push(weight);
                    }
                }
                self.scratch.fused_moe_situ(
                    &self.backend,
                    fused,
                    &ffn_cur,
                    &ids,
                    &wts,
                    &mut moe_out,
                    t,
                    k_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )?;
            }
            InklingMoe::Split {
                gate_up_exps,
                down_exps,
            } => {
                let mut gu_bufs = vec![vec![0f32; 2 * ff_e]; k_used];
                let mut act_bufs = vec![vec![0f32; ff_e]; k_used];
                let mut down_bufs = vec![vec![0f32; e]; k_used];
                for tok in 0..t {
                    let chosen = route_experts(
                        &r_logits[tok * self.cfg.n_expert..(tok + 1) * self.cfg.n_expert],
                        self.layers[ip].ffn_exp_probs_b.as_deref(),
                        router_kind,
                        k_used,
                    );
                    let ht = &ffn_cur[tok * e..(tok + 1) * e];
                    let ot = &mut moe_out[tok * e..(tok + 1) * e];
                    {
                        let mut ops: Vec<(&B::Matrix<'_>, &mut [f32])> = chosen
                            .iter()
                            .zip(gu_bufs.iter_mut())
                            .map(|(&(exp_id, _), buf)| (&gate_up_exps[exp_id], buf.as_mut_slice()))
                            .collect();
                        self.scratch
                            .matmul_shared_in(&self.backend, ht, &mut ops, 1)?;
                    }
                    for (gu, act) in gu_bufs.iter().zip(act_bufs.iter_mut()).take(chosen.len()) {
                        for i in 0..ff_e {
                            act[i] = situ(
                                gu[i],
                                gu[ff_e + i],
                                self.cfg.situ_beta,
                                self.cfg.situ_linear_beta,
                            );
                        }
                    }
                    {
                        let mut ops: Vec<(&B::Matrix<'_>, &[f32], &mut [f32])> = chosen
                            .iter()
                            .zip(act_bufs.iter())
                            .zip(down_bufs.iter_mut())
                            .map(|((&(exp_id, _), act), out)| {
                                (&down_exps[exp_id], act.as_slice(), out.as_mut_slice())
                            })
                            .collect();
                        self.scratch.matmul_batch(&self.backend, &mut ops, 1)?;
                    }
                    for (&(_, weight), e_out) in chosen.iter().zip(down_bufs.iter()) {
                        axpy(weight, e_out, ot);
                    }
                }
            }
        }

        let ffn_out = shortconv_residual(
            &moe_out,
            &self.layers[ip].ffn_post_conv,
            None,
            &mut st.slots[slot].conv_ffn,
            e,
            1,
            n_conv,
            t,
        );
        let mut out = ffn_inp;
        axpy(1.0, &ffn_out, &mut out);
        if let Some(cv) = &self.control_vector {
            cv.apply_host(slot, &mut out);
        }
        if let Some(cap) = &mut self.capture_last {
            cap.push(out[(t - 1) * e..t * e].to_vec());
        }
        Ok(out)
    }

    /// Batched cross-pass control for Q, K, V (2 GPU syncs total instead of 9).
    fn apply_control_qkv(
        &mut self,
        inputs: &mut [Vec<f32>; 3],
        msgs: &[f32],
        loop_idx: usize,
        t: usize,
    ) -> Result<(), UniversalError<B::Error>> {
        let e = self.cfg.n_embd;
        let rank = self.cfg.gate_rank;
        let msg_v = [
            extract_query(msgs, 0, 4, t, e),
            extract_query(msgs, 1, 4, t, e),
            extract_query(msgs, 2, 4, t, e),
        ];
        let mut cats = [
            vec![0f32; t * 2 * e],
            vec![0f32; t * 2 * e],
            vec![0f32; t * 2 * e],
        ];
        for j in 0..3 {
            let mut cn = inputs[j].clone();
            let mut mn = msg_v[j].clone();
            rms_norm_inplace(&mut cn, None, 1e-6, e);
            rms_norm_inplace(&mut mn, None, 1e-6, e);
            for tok in 0..t {
                cats[j][tok * 2 * e..tok * 2 * e + e].copy_from_slice(&cn[tok * e..(tok + 1) * e]);
                cats[j][tok * 2 * e + e..(tok + 1) * 2 * e]
                    .copy_from_slice(&mn[tok * e..(tok + 1) * e]);
            }
        }
        let mut g0 = vec![0f32; t * rank];
        let mut g1 = vec![0f32; t * rank];
        let mut g2 = vec![0f32; t * rank];
        let ll = &self.loop_layers[loop_idx];
        self.scratch.matmul_batch(
            &self.backend,
            &mut [
                (&ll.ctrl_down[0], &cats[0], &mut g0),
                (&ll.ctrl_down[1], &cats[1], &mut g1),
                (&ll.ctrl_down[2], &cats[2], &mut g2),
            ],
            t,
        )?;
        let mut ga0 = vec![0f32; t * e];
        let mut fo0 = vec![0f32; t * e];
        let mut ga1 = vec![0f32; t * e];
        let mut fo1 = vec![0f32; t * e];
        let mut ga2 = vec![0f32; t * e];
        let mut fo2 = vec![0f32; t * e];
        self.scratch.matmul_batch(
            &self.backend,
            &mut [
                (&ll.ctrl_gain[0], &g0, &mut ga0),
                (&ll.ctrl_forget[0], &g0, &mut fo0),
                (&ll.ctrl_gain[1], &g1, &mut ga1),
                (&ll.ctrl_forget[1], &g1, &mut fo1),
                (&ll.ctrl_gain[2], &g2, &mut ga2),
                (&ll.ctrl_forget[2], &g2, &mut fo2),
            ],
            t,
        )?;
        let pairs = [(&ga0, &fo0), (&ga1, &fo1), (&ga2, &fo2)];
        for (j, (ga, fo)) in pairs.into_iter().enumerate() {
            for i in 0..t * e {
                let g = ga[i].tanh();
                let f = fo[i].tanh();
                inputs[j][i] = (1.0 - f) * inputs[j][i] + g * msg_v[j][i];
            }
        }
        Ok(())
    }

    fn apply_control(
        &mut self,
        cur: &[f32],
        message: &[f32],
        loop_idx: usize,
        ctrl: usize,
        t: usize,
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        let e = self.cfg.n_embd;
        let rank = self.cfg.gate_rank;
        let mut cur_n = cur.to_vec();
        let mut msg_n = message.to_vec();
        rms_norm_inplace(&mut cur_n, None, 1e-6, e);
        rms_norm_inplace(&mut msg_n, None, 1e-6, e);

        let mut cat = vec![0f32; t * 2 * e];
        for tok in 0..t {
            cat[tok * 2 * e..tok * 2 * e + e].copy_from_slice(&cur_n[tok * e..(tok + 1) * e]);
            cat[tok * 2 * e + e..(tok + 1) * 2 * e].copy_from_slice(&msg_n[tok * e..(tok + 1) * e]);
        }
        let mut gate = vec![0f32; t * rank];
        let mut gain = vec![0f32; t * e];
        let mut forget = vec![0f32; t * e];
        self.scratch.matmul(
            &self.backend,
            &self.loop_layers[loop_idx].ctrl_down[ctrl],
            &cat,
            &mut gate,
            t,
        )?;
        self.scratch.matmul_shared_in(
            &self.backend,
            &gate,
            &mut [
                (&self.loop_layers[loop_idx].ctrl_gain[ctrl], &mut gain),
                (&self.loop_layers[loop_idx].ctrl_forget[ctrl], &mut forget),
            ],
            t,
        )?;

        let mut out = vec![0f32; t * e];
        for i in 0..t * e {
            let g = gain[i].tanh();
            let f = forget[i].tanh();
            out[i] = (1.0 - f) * cur[i] + g * message[i];
        }
        Ok(out)
    }
}

/// Depth attention residual mix (`inkling2.cpp::mix`).
/// Returns `[t * n_queries * e]` laid out token-major (`tok -> q -> e`).
fn depth_mix(
    blocks: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    t: usize,
    e: usize,
) -> Vec<f32> {
    // States order: [blocks.last(), ..., blocks.first(), cur], each RMS-normalized (eps=1e-6).
    let n_states = blocks.len() + 1;
    let inv_sqrt = 1.0 / (e as f32).sqrt();
    let mut out = vec![0f32; t * n_queries * e];
    let mut normed = vec![0f32; n_states * e];
    let mut scores = vec![0f32; n_states];

    for tok in 0..t {
        for (si, blk) in blocks.iter().rev().enumerate() {
            rms_norm_rows(
                &blk[tok * e..(tok + 1) * e],
                None,
                1e-6,
                &mut normed[si * e..(si + 1) * e],
                e,
            );
        }
        rms_norm_rows(
            &cur[tok * e..(tok + 1) * e],
            None,
            1e-6,
            &mut normed[blocks.len() * e..n_states * e],
            e,
        );

        for q in 0..n_queries {
            let qv = &query[q * e..(q + 1) * e];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..n_states {
                let sv = &normed[s * e..(s + 1) * e];
                let mut dot = 0.0f32;
                for i in 0..e {
                    dot += sv[i] * qv[i];
                }
                let sc = dot * inv_sqrt;
                scores[s] = sc;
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
            let dst = &mut out[(tok * n_queries + q) * e..(tok * n_queries + q + 1) * e];
            for s in 0..n_states {
                let w = scores[s] * inv;
                let sv = &normed[s * e..(s + 1) * e];
                for i in 0..e {
                    dst[i] += w * sv[i];
                }
            }
        }
    }
    out
}

fn extract_query(mixed: &[f32], q: usize, n_queries: usize, t: usize, e: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * e];
    for tok in 0..t {
        out[tok * e..(tok + 1) * e]
            .copy_from_slice(&mixed[(tok * n_queries + q) * e..(tok * n_queries + q + 1) * e]);
    }
    out
}

/// Causal short convolution with optional dynamic per-head taps and scaled residual
/// (`inkling2.cpp::convolve`).
#[allow(clippy::too_many_arguments)]
fn shortconv_residual(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    state: &mut [f32],
    n_channels: usize,
    n_heads: usize,
    n_conv: usize,
    t: usize,
) -> Vec<f32> {
    let d_conv = n_conv - 1;
    let ch_per_head = (n_channels / n_heads.max(1)).max(1);
    let inv_norm = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let mut out = vec![0f32; t * n_channels];

    for tok in 0..t {
        let c_in = &cur[tok * n_channels..(tok + 1) * n_channels];
        let c_out = &mut out[tok * n_channels..(tok + 1) * n_channels];
        let dyn_tok = dynamic.map(|d| &d[tok * n_heads * n_conv..(tok + 1) * n_heads * n_conv]);

        for ch in 0..n_channels {
            let st_ch = &mut state[ch * d_conv..(ch + 1) * d_conv];
            let w_ch = &weight[ch * n_conv..(ch + 1) * n_conv];
            let mut acc = 0.0f32;
            for k in 0..d_conv {
                acc += st_ch[k] * w_ch[k];
            }
            acc += c_in[ch] * w_ch[d_conv];

            if let Some(dt) = dyn_tok {
                let h = ch / ch_per_head;
                let taps = &dt[h * n_conv..(h + 1) * n_conv];
                // lag=0 reads current input (window index n_conv - 1), lag=k reads n_conv - 1 - k.
                acc += c_in[ch] * taps[0];
                for (lag, &tap) in taps.iter().enumerate().take(n_conv).skip(1) {
                    let past_idx = d_conv - lag;
                    acc += st_ch[past_idx] * tap;
                }
            }

            if d_conv > 1 {
                st_ch.copy_within(1..d_conv, 0);
            }
            st_ch[d_conv - 1] = c_in[ch];
            c_out[ch] = (c_in[ch] + acc) * inv_norm;
        }
    }
    out
}

/// Optional per-channel scale followed by per-head L2 norm clipping to `threshold`.
fn clip_l2_rows(
    x: &mut [f32],
    scale: Option<&[f32]>,
    threshold: f32,
    head_dim: usize,
    n_head: usize,
    t: usize,
) {
    let row_dim = n_head * head_dim;
    for tok in 0..t {
        let row = &mut x[tok * row_dim..(tok + 1) * row_dim];
        if let Some(sc) = scale {
            for (v, &s) in row.iter_mut().zip(sc) {
                *v *= s;
            }
        }
        for h in 0..n_head {
            let hd = &mut row[h * head_dim..(h + 1) * head_dim];
            let mut ss = 0.0f64;
            for &v in hd.iter() {
                ss += (v as f64) * (v as f64);
            }
            let norm = ss.sqrt() as f32;
            if norm > threshold {
                let f = threshold / norm;
                for v in hd.iter_mut() {
                    *v *= f;
                }
            }
        }
    }
}

//! Fast CPU forward for general MoE architectures (M20 P4.1–P4.3):
//! - `qwen3moe` / `qwen3next` (GQA + QK-norm + NeoX RoPE + softmax top-k MoE)
//! - `mixtral` / `gpt-oss` (GQA + NORM RoPE + sliding window + softmax top-k MoE)
//! - `deepseek2` (MLA compressed latent KV cache + decoupled RoPE + sigmoid group-limited MoE +
//!   optional `exp_probs_b` bias + shared experts + leading dense layers)
//!
//! Uses [`FastMatrix`] and [`ThreadPool`] directly with zero impact on existing `qwen4exp` or
//! `nemochonk` hot paths.

use std::time::Duration;

use rustico_backend::QTensor;
use rustico_gguf::{GgufModel, TensorInfo};
use rustico_model::moe_arch::{AttentionKind, GeneralMoeConfig, RouterKind};

use crate::fast::FastMatrix;
use crate::fast::matrix::{Activations, each};
use crate::kernels::experts::Out;
use crate::kernels::float;
use crate::reference::{Matrix, WeightError, sigmoid};
use crate::threads::{ThreadPool, physical_cores};

const SPIN: Duration = Duration::from_micros(300);

#[allow(clippy::large_enum_variant)]
enum LayerAttn<'m> {
    Gqa {
        wq: FastMatrix<'m>,
        wk: FastMatrix<'m>,
        wv: FastMatrix<'m>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        wo: FastMatrix<'m>,
    },
    Mla {
        /// Either direct `attn_q` (`q_lora_rank == 0`) or `q_a` + `q_a_norm` + `q_b`.
        wq_direct: Option<FastMatrix<'m>>,
        wq_a: Option<FastMatrix<'m>>,
        wq_a_norm: Option<Vec<f32>>,
        wq_b: Option<FastMatrix<'m>>,
        wkv_a: FastMatrix<'m>,
        kv_a_norm: Vec<f32>,
        wkv_b: FastMatrix<'m>,
        wo: FastMatrix<'m>,
    },
}

struct SharedFfn<'m> {
    wgate: FastMatrix<'m>,
    wup: FastMatrix<'m>,
    wdown: FastMatrix<'m>,
}

#[allow(clippy::large_enum_variant)]
enum LayerFfn<'m> {
    Dense(SharedFfn<'m>),
    Moe {
        router: FastMatrix<'m>,
        exp_probs_b: Option<Vec<f32>>,
        gate_exps: Vec<FastMatrix<'m>>,
        up_exps: Vec<FastMatrix<'m>>,
        down_exps: Vec<FastMatrix<'m>>,
        shared: Option<SharedFfn<'m>>,
    },
}

struct Layer<'m> {
    attn_norm: Vec<f32>,
    attn: LayerAttn<'m>,
    ffn_norm: Vec<f32>,
    ffn: LayerFfn<'m>,
}

/// Per-sequence KV cache: either standard GQA `(K, V)` or MLA compressed latent `(c_kv, k_pe)`.
pub struct GeneralMoeState {
    pub pos: usize,
    max_ctx: usize,
    /// For GQA: `[layer][pos * kv_dim]`; for MLA: `[layer][pos * kv_lora_rank]` (`c_kv`).
    k: Vec<Vec<f32>>,
    /// For GQA: `[layer][pos * kv_dim]`; for MLA: `[layer][pos * qk_rope_head_dim]` (`k_pe`).
    v: Vec<Vec<f32>>,
}

impl GeneralMoeState {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }
}

pub struct GeneralMoeCpu<'m> {
    cfg: GeneralMoeConfig,
    ctx: usize,
    n_threads: usize,
    pool: ThreadPool,
    embd_rows: Matrix<'m>,
    output: FastMatrix<'m>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'m>>,
    acts: Activations,
    control_vector: Option<rustico_model::ControlVector>,
    capture_last: Option<Vec<Vec<f32>>>,
}

fn load_tensor<'m>(
    m: &'m GgufModel,
    name: &str,
) -> Result<(&'m TensorInfo, &'m [u8]), WeightError> {
    let info = m
        .tensor(name)
        .ok_or_else(|| WeightError::Missing(name.to_owned()))?;
    let data = m
        .tensor_data(name)
        .ok_or_else(|| WeightError::Missing(name.to_owned()))?;
    Ok((info, data))
}

fn load_vec(m: &GgufModel, name: &str) -> Result<Vec<f32>, WeightError> {
    let (info, data) = load_tensor(m, name)?;
    let n = info.n_elements() as usize;
    let mut out = vec![0f32; n];
    rustico_quant::dequantize(info.ty, data, &mut out).map_err(|e| WeightError::Shape {
        name: name.to_owned(),
        msg: e.to_string(),
    })?;
    Ok(out)
}

fn load_vec_opt(m: &GgufModel, name: &str) -> Result<Option<Vec<f32>>, WeightError> {
    if m.tensor(name).is_none() {
        return Ok(None);
    }
    load_vec(m, name).map(Some)
}

fn load_matrix<'m>(m: &'m GgufModel, name: &str) -> Result<FastMatrix<'m>, WeightError> {
    let (info, data) = load_tensor(m, name)?;
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    let qt = QTensor::new(&info.name, info.ty, [cols, rows, 1], data).map_err(|e| {
        WeightError::Shape {
            name: name.to_owned(),
            msg: e.to_string(),
        }
    })?;
    FastMatrix::new(&qt)
}

/// Splits a 3D stacked expert tensor `[cols, rows, n_expert]` into `n_expert` per-expert
/// [`FastMatrix`] views (zero copies).
fn load_expert_stack<'m>(
    m: &'m GgufModel,
    name: &str,
    n_expert: usize,
) -> Result<Vec<FastMatrix<'m>>, WeightError> {
    let (info, data) = load_tensor(m, name)?;
    if info.dims.len() < 3 || info.dims[2] as usize != n_expert {
        return Err(WeightError::Shape {
            name: name.to_owned(),
            msg: format!(
                "expected 3D tensor with {n_expert} experts, got {:?}",
                info.dims
            ),
        });
    }
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    let per_bytes = data.len() / n_expert;
    let mut out = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let slice = &data[e * per_bytes..(e + 1) * per_bytes];
        let qt = QTensor::new(&info.name, info.ty, [cols, rows, 1], slice).map_err(|err| {
            WeightError::Shape {
                name: name.to_owned(),
                msg: err.to_string(),
            }
        })?;
        out.push(FastMatrix::new(&qt)?);
    }
    Ok(out)
}

impl<'m> GeneralMoeCpu<'m> {
    pub fn new(
        cfg: GeneralMoeConfig,
        m: &'m GgufModel,
        ctx: usize,
        threads: Option<usize>,
    ) -> Result<Self, WeightError> {
        let cores = physical_cores();
        let n_threads = threads.unwrap_or(cores.len()).max(1);
        let pin = (n_threads <= cores.len()).then_some(&cores[..]);
        let pool = ThreadPool::with_spin(n_threads, pin, SPIN);

        let (ei, ed) = load_tensor(m, "token_embd.weight")?;
        let embd_qt = QTensor::new(
            &ei.name,
            ei.ty,
            [ei.dims[0] as usize, ei.dims[1] as usize, 1],
            ed,
        )
        .map_err(|e| WeightError::Shape {
            name: "token_embd.weight".into(),
            msg: e.to_string(),
        })?;
        let embd_rows = Matrix::from_view(&embd_qt)?;
        let output = if cfg.tied_output {
            FastMatrix::new(&embd_qt)?
        } else {
            load_matrix(m, "output.weight")?
        };
        let output_norm = load_vec(m, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let attn_norm = load_vec(m, &format!("blk.{il}.attn_norm.weight"))?;
            let attn = match &cfg.attention {
                AttentionKind::Gqa { .. } => LayerAttn::Gqa {
                    wq: load_matrix(m, &format!("blk.{il}.attn_q.weight"))?,
                    wk: load_matrix(m, &format!("blk.{il}.attn_k.weight"))?,
                    wv: load_matrix(m, &format!("blk.{il}.attn_v.weight"))?,
                    q_norm: load_vec_opt(m, &format!("blk.{il}.attn_q_norm.weight"))?,
                    k_norm: load_vec_opt(m, &format!("blk.{il}.attn_k_norm.weight"))?,
                    wo: load_matrix(m, &format!("blk.{il}.attn_output.weight"))?,
                },
                AttentionKind::Mla { q_lora_rank, .. } => {
                    let (wq_direct, wq_a, wq_a_norm, wq_b) = if *q_lora_rank == 0 {
                        (
                            Some(load_matrix(m, &format!("blk.{il}.attn_q.weight"))?),
                            None,
                            None,
                            None,
                        )
                    } else {
                        (
                            None,
                            Some(load_matrix(m, &format!("blk.{il}.attn_q_a.weight"))?),
                            Some(load_vec(m, &format!("blk.{il}.attn_q_a_norm.weight"))?),
                            Some(load_matrix(m, &format!("blk.{il}.attn_q_b.weight"))?),
                        )
                    };
                    LayerAttn::Mla {
                        wq_direct,
                        wq_a,
                        wq_a_norm,
                        wq_b,
                        wkv_a: load_matrix(m, &format!("blk.{il}.attn_kv_a_mqa.weight"))?,
                        kv_a_norm: load_vec(m, &format!("blk.{il}.attn_kv_a_norm.weight"))?,
                        wkv_b: load_matrix(m, &format!("blk.{il}.attn_kv_b.weight"))?,
                        wo: load_matrix(m, &format!("blk.{il}.attn_output.weight"))?,
                    }
                }
            };
            let ffn_norm = load_vec(m, &format!("blk.{il}.ffn_norm.weight"))?;
            let ffn = if il < cfg.n_leading_dense {
                LayerFfn::Dense(SharedFfn {
                    wgate: load_matrix(m, &format!("blk.{il}.ffn_gate.weight"))?,
                    wup: load_matrix(m, &format!("blk.{il}.ffn_up.weight"))?,
                    wdown: load_matrix(m, &format!("blk.{il}.ffn_down.weight"))?,
                })
            } else {
                let shared = if m
                    .tensor(&format!("blk.{il}.ffn_gate_shexp.weight"))
                    .is_some()
                {
                    Some(SharedFfn {
                        wgate: load_matrix(m, &format!("blk.{il}.ffn_gate_shexp.weight"))?,
                        wup: load_matrix(m, &format!("blk.{il}.ffn_up_shexp.weight"))?,
                        wdown: load_matrix(m, &format!("blk.{il}.ffn_down_shexp.weight"))?,
                    })
                } else {
                    None
                };
                LayerFfn::Moe {
                    router: load_matrix(m, &format!("blk.{il}.ffn_gate_inp.weight"))?,
                    exp_probs_b: load_vec_opt(m, &format!("blk.{il}.exp_probs_b.bias"))?,
                    gate_exps: load_expert_stack(
                        m,
                        &format!("blk.{il}.ffn_gate_exps.weight"),
                        cfg.n_expert,
                    )?,
                    up_exps: load_expert_stack(
                        m,
                        &format!("blk.{il}.ffn_up_exps.weight"),
                        cfg.n_expert,
                    )?,
                    down_exps: load_expert_stack(
                        m,
                        &format!("blk.{il}.ffn_down_exps.weight"),
                        cfg.n_expert,
                    )?,
                    shared,
                }
            };
            layers.push(Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
            });
        }

        Ok(Self {
            cfg,
            ctx,
            n_threads,
            pool,
            embd_rows,
            output,
            output_norm,
            layers,
            acts: Activations::default(),
            control_vector: None,
            capture_last: None,
        })
    }

    pub fn set_control_vector(&mut self, cv: rustico_model::ControlVector) {
        self.control_vector = Some(cv);
    }

    pub fn begin_capture(&mut self) {
        self.capture_last = Some(Vec::with_capacity(self.cfg.n_layer));
    }

    pub fn take_capture(&mut self) -> Vec<Vec<f32>> {
        self.capture_last.take().unwrap_or_default()
    }

    pub fn config(&self) -> &GeneralMoeConfig {
        &self.cfg
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn threads(&self) -> usize {
        self.n_threads
    }

    pub fn new_state(&self) -> GeneralMoeState {
        let (k_row, v_row) = match &self.cfg.attention {
            AttentionKind::Gqa {
                n_head_kv,
                head_dim,
                ..
            } => (n_head_kv * head_dim, n_head_kv * head_dim),
            AttentionKind::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => (*kv_lora_rank, *qk_rope_head_dim),
        };
        GeneralMoeState {
            pos: 0,
            max_ctx: self.ctx,
            k: (0..self.cfg.n_layer)
                .map(|_| vec![0f32; self.ctx * k_row])
                .collect(),
            v: (0..self.cfg.n_layer)
                .map(|_| vec![0f32; self.ctx * v_row])
                .collect(),
        }
    }

    pub fn forward(
        &mut self,
        st: &mut GeneralMoeState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, WeightError> {
        self.forward_inner(st, tokens, want_logits, false)
    }

    pub fn verify(
        &mut self,
        st: &mut GeneralMoeState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, WeightError> {
        Ok(self
            .forward_inner(st, tokens, true, true)?
            .unwrap_or_default())
    }

    fn forward_inner(
        &mut self,
        st: &mut GeneralMoeState,
        tokens: &[u32],
        want_logits: bool,
        all_logits: bool,
    ) -> Result<Option<Vec<f32>>, WeightError> {
        let t = tokens.len();
        if t == 0 {
            return Ok(None);
        }
        if st.pos + t > st.max_ctx {
            return Err(WeightError::Shape {
                name: "ctx".into(),
                msg: format!("context full: {} + {t} > {}", st.pos, st.max_ctx),
            });
        }
        let e = self.cfg.n_embd;
        let nh = self.cfg.n_head;
        let pos0 = st.pos;
        let mut x = vec![0f32; t * e];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embd_rows
                .row(tok as usize, &mut x[i * e..(i + 1) * e])?;
        }
        let mut h = vec![0f32; t * e];
        let mut o = vec![0f32; t * e];

        for (il, layer) in self.layers.iter().enumerate() {
            for i in 0..t {
                float::rms_norm(
                    &x[i * e..(i + 1) * e],
                    Some(&layer.attn_norm),
                    self.cfg.rms_eps,
                    &mut h[i * e..(i + 1) * e],
                );
            }
            match (&self.cfg.attention, &layer.attn) {
                (
                    AttentionKind::Gqa {
                        n_head_kv,
                        head_dim,
                        sliding_window,
                        ..
                    },
                    LayerAttn::Gqa {
                        wq,
                        wk,
                        wv,
                        q_norm,
                        k_norm,
                        wo,
                    },
                ) => {
                    let (nkv, hd) = (*n_head_kv, *head_dim);
                    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
                    let mut q = vec![0f32; t * q_dim];
                    let mut k = vec![0f32; t * kv_dim];
                    let mut v = vec![0f32; t * kv_dim];
                    wq.mul(&self.pool, &mut self.acts, &h, &mut q, t)?;
                    wk.mul(&self.pool, &mut self.acts, &h, &mut k, t)?;
                    wv.mul(&self.pool, &mut self.acts, &h, &mut v, t)?;
                    if let Some(qn) = q_norm {
                        rms_norm_heads(&mut q, t * nh, hd, qn, self.cfg.rms_eps);
                    }
                    if let Some(kn) = k_norm {
                        rms_norm_heads(&mut k, t * nkv, hd, kn, self.cfg.rms_eps);
                    }
                    let half = self.cfg.rope_dims / 2;
                    for i in 0..t {
                        let p = (pos0 + i) as f32;
                        apply_rope(
                            &mut q[i * q_dim..(i + 1) * q_dim],
                            nh,
                            hd,
                            half,
                            p,
                            self.cfg.rope_freq_base,
                            self.cfg.rope_neox,
                        );
                        apply_rope(
                            &mut k[i * kv_dim..(i + 1) * kv_dim],
                            nkv,
                            hd,
                            half,
                            p,
                            self.cfg.rope_freq_base,
                            self.cfg.rope_neox,
                        );
                    }
                    let k_cache = &mut st.k[il];
                    let v_cache = &mut st.v[il];
                    k_cache[pos0 * kv_dim..(pos0 + t) * kv_dim].copy_from_slice(&k);
                    v_cache[pos0 * kv_dim..(pos0 + t) * kv_dim].copy_from_slice(&v);
                    let mut attn_out = vec![0f32; t * q_dim];
                    let k_ref: &[f32] = k_cache;
                    let v_ref: &[f32] = v_cache;
                    let q_ref: &[f32] = &q;
                    let out_ptr = Out(attn_out.as_mut_ptr());
                    let scale = 1.0 / (hd as f32).sqrt();
                    let group = nh / nkv.max(1);
                    let sw = *sliding_window;
                    each(&self.pool, t * nh, &|job| {
                        let ti = job / nh;
                        let head = job % nh;
                        let kvh = head / group;
                        let end = pos0 + ti + 1;
                        let start = sw.map_or(0, |w| end.saturating_sub(w));
                        let len = end - start;
                        let qh = &q_ref[ti * q_dim + head * hd..ti * q_dim + (head + 1) * hd];
                        let mut scores = vec![0f32; len];
                        let mut max_s = f32::NEG_INFINITY;
                        for (idx, s) in (start..end).enumerate() {
                            let koff = s * kv_dim + kvh * hd;
                            let val = float::dot(qh, &k_ref[koff..koff + hd]) * scale;
                            scores[idx] = val;
                            max_s = max_s.max(val);
                        }
                        let mut sum_e = 0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            sum_e += *sc;
                        }
                        let inv = 1.0 / sum_e;
                        let mut acc = vec![0f32; hd];
                        for (idx, s) in (start..end).enumerate() {
                            let p = scores[idx] * inv;
                            let voff = s * kv_dim + kvh * hd;
                            float::axpy(p, &v_ref[voff..voff + hd], &mut acc);
                        }
                        // SAFETY: disjoint slice per `(ti, head)`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                acc.as_ptr(),
                                out_ptr.at(ti * q_dim + head * hd),
                                hd,
                            );
                        }
                    });
                    wo.mul(&self.pool, &mut self.acts, &attn_out, &mut o, t)?;
                }
                (
                    AttentionKind::Mla {
                        q_lora_rank,
                        kv_lora_rank,
                        qk_nope_head_dim,
                        qk_rope_head_dim,
                        v_head_dim,
                    },
                    LayerAttn::Mla {
                        wq_direct,
                        wq_a,
                        wq_a_norm,
                        wq_b,
                        wkv_a,
                        kv_a_norm,
                        wkv_b,
                        wo,
                    },
                ) => {
                    let (ql, kvl, dn, dr, dv) = (
                        *q_lora_rank,
                        *kv_lora_rank,
                        *qk_nope_head_dim,
                        *qk_rope_head_dim,
                        *v_head_dim,
                    );
                    let qk_hd = dn + dr;
                    let mut q = vec![0f32; t * nh * qk_hd];
                    if let Some(wq) = wq_direct {
                        wq.mul(&self.pool, &mut self.acts, &h, &mut q, t)?;
                    } else {
                        let mut qa = vec![0f32; t * ql];
                        wq_a.as_ref().expect("q_a").mul(
                            &self.pool,
                            &mut self.acts,
                            &h,
                            &mut qa,
                            t,
                        )?;
                        let norm = wq_a_norm.as_ref().expect("q_a_norm");
                        let mut qan = vec![0f32; t * ql];
                        for i in 0..t {
                            float::rms_norm(
                                &qa[i * ql..(i + 1) * ql],
                                Some(norm),
                                self.cfg.rms_eps,
                                &mut qan[i * ql..(i + 1) * ql],
                            );
                        }
                        wq_b.as_ref().expect("q_b").mul(
                            &self.pool,
                            &mut self.acts,
                            &qan,
                            &mut q,
                            t,
                        )?;
                    }
                    // Decoupled RoPE on the trailing `dr` dims of each query head.
                    for i in 0..t {
                        let p = (pos0 + i) as f32;
                        for head in 0..nh {
                            let off = (i * nh + head) * qk_hd + dn;
                            apply_rope(
                                &mut q[off..off + dr],
                                1,
                                dr,
                                dr / 2,
                                p,
                                self.cfg.rope_freq_base,
                                false,
                            );
                        }
                    }
                    // Compressed KV projection: `[kv_lora_rank + qk_rope_head_dim]` per token.
                    let kv_a_dim = kvl + dr;
                    let mut kv_a = vec![0f32; t * kv_a_dim];
                    wkv_a.mul(&self.pool, &mut self.acts, &h, &mut kv_a, t)?;
                    let k_cache = &mut st.k[il];
                    let v_cache = &mut st.v[il];
                    for i in 0..t {
                        let row = &kv_a[i * kv_a_dim..(i + 1) * kv_a_dim];
                        let p = (pos0 + i) as f32;
                        // Store normalized compressed latent `c_kv` in `k_cache`.
                        float::rms_norm(
                            &row[..kvl],
                            Some(kv_a_norm),
                            self.cfg.rms_eps,
                            &mut k_cache[(pos0 + i) * kvl..(pos0 + i + 1) * kvl],
                        );
                        // Store RoPE'd shared `k_pe` in `v_cache`.
                        let dst_pe = &mut v_cache[(pos0 + i) * dr..(pos0 + i + 1) * dr];
                        dst_pe.copy_from_slice(&row[kvl..kvl + dr]);
                        apply_rope(dst_pe, 1, dr, dr / 2, p, self.cfg.rope_freq_base, false);
                    }
                    // Expand cached latent `c_kv[0..pos0+t]` via `wkv_b` into `(k_nope, v)`.
                    let total_seq = pos0 + t;
                    let kv_b_dim = nh * (dn + dv);
                    let mut kv_b = vec![0f32; total_seq * kv_b_dim];
                    wkv_b.mul(
                        &self.pool,
                        &mut self.acts,
                        &k_cache[..total_seq * kvl],
                        &mut kv_b,
                        total_seq,
                    )?;
                    let mut attn_out = vec![0f32; t * nh * dv];
                    let scale = 1.0 / (qk_hd as f32).sqrt();
                    let pe_ref: &[f32] = v_cache;
                    let q_ref: &[f32] = &q;
                    let kvb_ref: &[f32] = &kv_b;
                    let out_ptr = Out(attn_out.as_mut_ptr());
                    each(&self.pool, t * nh, &|job| {
                        let ti = job / nh;
                        let head = job % nh;
                        let seq_len = pos0 + ti + 1;
                        let q_base = (ti * nh + head) * qk_hd;
                        let q_nope = &q_ref[q_base..q_base + dn];
                        let q_pe = &q_ref[q_base + dn..q_base + qk_hd];
                        let mut scores = vec![0f32; seq_len];
                        let mut max_s = f32::NEG_INFINITY;
                        for s in 0..seq_len {
                            let kb = (s * nh + head) * (dn + dv);
                            let d_nope = float::dot(q_nope, &kvb_ref[kb..kb + dn]);
                            let d_pe = float::dot(q_pe, &pe_ref[s * dr..(s + 1) * dr]);
                            let val = (d_nope + d_pe) * scale;
                            scores[s] = val;
                            max_s = max_s.max(val);
                        }
                        let mut sum_e = 0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            sum_e += *sc;
                        }
                        let inv = 1.0 / sum_e;
                        let mut acc = vec![0f32; dv];
                        for (s, &w_s) in scores.iter().enumerate() {
                            let p = w_s * inv;
                            let vb = (s * nh + head) * (dn + dv) + dn;
                            float::axpy(p, &kvb_ref[vb..vb + dv], &mut acc);
                        }
                        // SAFETY: disjoint slice per `(ti, head)`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                acc.as_ptr(),
                                out_ptr.at((ti * nh + head) * dv),
                                dv,
                            );
                        }
                    });
                    wo.mul(&self.pool, &mut self.acts, &attn_out, &mut o, t)?;
                }
                _ => unreachable!(),
            }
            float::axpy(1.0, &o, &mut x);

            // FFN / MoE
            for i in 0..t {
                float::rms_norm(
                    &x[i * e..(i + 1) * e],
                    Some(&layer.ffn_norm),
                    self.cfg.rms_eps,
                    &mut h[i * e..(i + 1) * e],
                );
            }
            match &layer.ffn {
                LayerFfn::Dense(ffn) => {
                    let ff = ffn.wgate.rows();
                    let mut g = vec![0f32; t * ff];
                    let mut u = vec![0f32; t * ff];
                    ffn.wgate.mul(&self.pool, &mut self.acts, &h, &mut g, t)?;
                    ffn.wup.mul(&self.pool, &mut self.acts, &h, &mut u, t)?;
                    float::swiglu(&mut g, &u);
                    ffn.wdown.mul(&self.pool, &mut self.acts, &g, &mut o, t)?;
                    float::axpy(1.0, &o, &mut x);
                }
                LayerFfn::Moe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                } => {
                    let ne = self.cfg.n_expert;
                    let k_used = self.cfg.n_expert_used;
                    let mut r_logits = vec![0f32; t * ne];
                    router.mul(&self.pool, &mut self.acts, &h, &mut r_logits, t)?;
                    o.fill(0.0);
                    let mut g_buf = vec![0f32; self.cfg.n_ff_expert];
                    let mut u_buf = vec![0f32; self.cfg.n_ff_expert];
                    let mut e_out = vec![0f32; e];
                    for ti in 0..t {
                        let chosen = route_experts(
                            &r_logits[ti * ne..(ti + 1) * ne],
                            exp_probs_b.as_deref(),
                            self.cfg.router,
                            k_used,
                        );
                        let ht = &h[ti * e..(ti + 1) * e];
                        let ot = &mut o[ti * e..(ti + 1) * e];
                        for (exp_id, weight) in chosen {
                            gate_exps[exp_id].mul(&self.pool, &mut self.acts, ht, &mut g_buf, 1)?;
                            up_exps[exp_id].mul(&self.pool, &mut self.acts, ht, &mut u_buf, 1)?;
                            float::swiglu(&mut g_buf, &u_buf);
                            down_exps[exp_id].mul(
                                &self.pool,
                                &mut self.acts,
                                &g_buf,
                                &mut e_out,
                                1,
                            )?;
                            float::axpy(weight, &e_out, ot);
                        }
                    }
                    if let Some(sh) = shared {
                        let ff = sh.wgate.rows();
                        let mut g = vec![0f32; t * ff];
                        let mut u = vec![0f32; t * ff];
                        let mut so = vec![0f32; t * e];
                        sh.wgate.mul(&self.pool, &mut self.acts, &h, &mut g, t)?;
                        sh.wup.mul(&self.pool, &mut self.acts, &h, &mut u, t)?;
                        float::swiglu(&mut g, &u);
                        sh.wdown.mul(&self.pool, &mut self.acts, &g, &mut so, t)?;
                        float::axpy(1.0, &so, &mut o);
                    }
                    float::axpy(1.0, &o, &mut x);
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
            for i in 0..t {
                float::rms_norm(
                    &x[i * e..(i + 1) * e],
                    Some(&self.output_norm),
                    self.cfg.rms_eps,
                    &mut normed[i * e..(i + 1) * e],
                );
            }
            let mut logits = vec![0f32; t * self.cfg.n_vocab];
            self.output
                .mul(&self.pool, &mut self.acts, &normed, &mut logits, t)?;
            return Ok(Some(logits));
        }
        let mut last = vec![0f32; e];
        float::rms_norm(
            &x[(t - 1) * e..t * e],
            Some(&self.output_norm),
            self.cfg.rms_eps,
            &mut last,
        );
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.output
            .mul(&self.pool, &mut self.acts, &last, &mut logits, 1)?;
        Ok(Some(logits))
    }
}

/// Selects `(expert_id, weight)` pairs according to `RouterKind`.
pub fn route_experts(
    logits: &[f32],
    bias: Option<&[f32]>,
    kind: RouterKind,
    k: usize,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let k = k.min(n);
    match kind {
        RouterKind::Softmax { norm_topk_prob } => {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, (v - max_v).exp()))
                .collect();
            let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
            let inv = 1.0 / sum.max(1e-20);
            for (_, p) in &mut probs {
                *p *= inv;
            }
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            probs.truncate(k);
            if norm_topk_prob {
                let s: f32 = probs.iter().map(|(_, p)| *p).sum();
                if s > 0.0 {
                    for (_, p) in &mut probs {
                        *p /= s;
                    }
                }
            }
            probs
        }
        RouterKind::Sigmoid {
            n_group,
            topk_group,
            scale,
        } => {
            let sig: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
            let biased: Vec<f32> = match bias {
                Some(b) => sig.iter().zip(b).map(|(&s, &bi)| s + bi).collect(),
                None => sig.clone(),
            };
            let g_size = (n / n_group.max(1)).max(1);
            let mut group_scores: Vec<(usize, f32)> = (0..n_group)
                .map(|g| {
                    let start = g * g_size;
                    let end = (start + g_size).min(n);
                    let mut vals: Vec<f32> = biased[start..end].to_vec();
                    vals.sort_by(|a, b| b.total_cmp(a));
                    let sc = vals.iter().take(2).sum::<f32>();
                    (g, sc)
                })
                .collect();
            group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut allowed = vec![false; n_group];
            for &(g, _) in group_scores.iter().take(topk_group) {
                allowed[g] = true;
            }
            let mut cands: Vec<(usize, f32)> = (0..n)
                .filter(|&i| allowed[(i / g_size).min(n_group - 1)])
                .map(|i| (i, biased[i]))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cands.truncate(k);
            let mut out: Vec<(usize, f32)> = cands.into_iter().map(|(i, _)| (i, sig[i])).collect();
            let s: f32 = out.iter().map(|(_, p)| *p).sum();
            let inv = if s > 0.0 { scale / s } else { scale };
            for (_, p) in &mut out {
                *p *= inv;
            }
            out
        }
    }
}

fn rms_norm_heads(buf: &mut [f32], n_heads: usize, hd: usize, w: &[f32], eps: f32) {
    let mut scratch = vec![0f32; hd];
    for h in 0..n_heads {
        let slice = &mut buf[h * hd..(h + 1) * hd];
        float::rms_norm(slice, Some(w), eps, &mut scratch);
        slice.copy_from_slice(&scratch);
    }
}

fn apply_rope(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    half: usize,
    pos: f32,
    freq_base: f32,
    neox: bool,
) {
    let inv_dim = -2.0 / (2 * half) as f32;
    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let angle = pos * freq_base.powf(i as f32 * inv_dim);
            let (s, c) = angle.sin_cos();
            if neox {
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            } else {
                let (a, b) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = a * c - b * s;
                head[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustico_gguf::writer::GgufWriter;
    use rustico_gguf::{GgmlType, Value};

    fn det_f32(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * n);
        for _ in 0..n {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((*seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn ones_f32(n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * n);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    }

    fn build_toy_moe(arch: &str) -> Vec<u8> {
        let mut s = 0x51a7_u64;
        let (e, ff, n_exp, k_used, nh, nkv, hd, vocab) = (32, 48, 4, 2, 4, 2, 8, 64);
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", Value::String(arch.into()));
        w.add_kv(format!("{arch}.block_count"), Value::U32(2));
        w.add_kv(format!("{arch}.context_length"), Value::U32(32));
        w.add_kv(format!("{arch}.embedding_length"), Value::U32(e as u32));
        w.add_kv(format!("{arch}.feed_forward_length"), Value::U32(ff as u32));
        w.add_kv(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(ff as u32),
        );
        w.add_kv(format!("{arch}.expert_count"), Value::U32(n_exp as u32));
        w.add_kv(
            format!("{arch}.expert_used_count"),
            Value::U32(k_used as u32),
        );
        w.add_kv(
            format!("{arch}.attention.head_count"),
            Value::U32(nh as u32),
        );
        if arch == "deepseek2" {
            w.add_kv(format!("{arch}.leading_dense_block_count"), Value::U32(1));
            w.add_kv(format!("{arch}.attention.q_lora_rank"), Value::U32(16));
            w.add_kv(format!("{arch}.attention.kv_lora_rank"), Value::U32(16));
            w.add_kv(format!("{arch}.rope.dimension_count"), Value::U32(4));
            w.add_kv(format!("{arch}.attention.key_length"), Value::U32(12));
            w.add_kv(format!("{arch}.attention.value_length"), Value::U32(8));
            w.add_kv(format!("{arch}.expert_group_count"), Value::U32(2));
            w.add_kv(format!("{arch}.expert_group_used_count"), Value::U32(1));
            w.add_kv(format!("{arch}.expert_weights_scale"), Value::F32(1.5));
            w.add_kv(format!("{arch}.expert_gating_func"), Value::U32(2));
        } else {
            w.add_kv(
                format!("{arch}.attention.head_count_kv"),
                Value::U32(nkv as u32),
            );
            w.add_kv(
                format!("{arch}.attention.key_length"),
                Value::U32(hd as u32),
            );
            if arch == "mixtral" {
                w.add_kv(format!("{arch}.attention.sliding_window"), Value::U32(3));
            }
        }
        let add = |w: &mut GgufWriter, name: String, dims: &[u64], data: Vec<u8>| {
            w.add_tensor(name, dims, GgmlType::F32, data).unwrap();
        };
        add(
            &mut w,
            "token_embd.weight".into(),
            &[e as u64, vocab as u64],
            det_f32(&mut s, e * vocab, 0.2),
        );
        add(
            &mut w,
            "output_norm.weight".into(),
            &[e as u64],
            ones_f32(e),
        );
        for il in 0..2 {
            add(
                &mut w,
                format!("blk.{il}.attn_norm.weight"),
                &[e as u64],
                ones_f32(e),
            );
            if arch == "deepseek2" {
                add(
                    &mut w,
                    format!("blk.{il}.attn_q_a.weight"),
                    &[e as u64, 16],
                    det_f32(&mut s, e * 16, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_q_a_norm.weight"),
                    &[16],
                    ones_f32(16),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_q_b.weight"),
                    &[16, (nh * 12) as u64],
                    det_f32(&mut s, 16 * nh * 12, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_kv_a_mqa.weight"),
                    &[e as u64, 20],
                    det_f32(&mut s, e * 20, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_kv_a_norm.weight"),
                    &[16],
                    ones_f32(16),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_kv_b.weight"),
                    &[16, (nh * 16) as u64],
                    det_f32(&mut s, 16 * nh * 16, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_output.weight"),
                    &[(nh * 8) as u64, e as u64],
                    det_f32(&mut s, nh * 8 * e, 0.1),
                );
            } else {
                add(
                    &mut w,
                    format!("blk.{il}.attn_q.weight"),
                    &[e as u64, (nh * hd) as u64],
                    det_f32(&mut s, e * nh * hd, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_k.weight"),
                    &[e as u64, (nkv * hd) as u64],
                    det_f32(&mut s, e * nkv * hd, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.attn_v.weight"),
                    &[e as u64, (nkv * hd) as u64],
                    det_f32(&mut s, e * nkv * hd, 0.1),
                );
                if arch == "qwen3moe" {
                    add(
                        &mut w,
                        format!("blk.{il}.attn_q_norm.weight"),
                        &[hd as u64],
                        ones_f32(hd),
                    );
                    add(
                        &mut w,
                        format!("blk.{il}.attn_k_norm.weight"),
                        &[hd as u64],
                        ones_f32(hd),
                    );
                }
                add(
                    &mut w,
                    format!("blk.{il}.attn_output.weight"),
                    &[(nh * hd) as u64, e as u64],
                    det_f32(&mut s, nh * hd * e, 0.1),
                );
            }
            add(
                &mut w,
                format!("blk.{il}.ffn_norm.weight"),
                &[e as u64],
                ones_f32(e),
            );
            if arch == "deepseek2" && il == 0 {
                add(
                    &mut w,
                    format!("blk.{il}.ffn_gate.weight"),
                    &[e as u64, ff as u64],
                    det_f32(&mut s, e * ff, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.ffn_up.weight"),
                    &[e as u64, ff as u64],
                    det_f32(&mut s, e * ff, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.ffn_down.weight"),
                    &[ff as u64, e as u64],
                    det_f32(&mut s, ff * e, 0.1),
                );
            } else {
                add(
                    &mut w,
                    format!("blk.{il}.ffn_gate_inp.weight"),
                    &[e as u64, n_exp as u64],
                    det_f32(&mut s, e * n_exp, 0.2),
                );
                if arch == "deepseek2" {
                    add(
                        &mut w,
                        format!("blk.{il}.exp_probs_b.bias"),
                        &[n_exp as u64],
                        det_f32(&mut s, n_exp, 0.05),
                    );
                    add(
                        &mut w,
                        format!("blk.{il}.ffn_gate_shexp.weight"),
                        &[e as u64, ff as u64],
                        det_f32(&mut s, e * ff, 0.1),
                    );
                    add(
                        &mut w,
                        format!("blk.{il}.ffn_up_shexp.weight"),
                        &[e as u64, ff as u64],
                        det_f32(&mut s, e * ff, 0.1),
                    );
                    add(
                        &mut w,
                        format!("blk.{il}.ffn_down_shexp.weight"),
                        &[ff as u64, e as u64],
                        det_f32(&mut s, ff * e, 0.1),
                    );
                }
                add(
                    &mut w,
                    format!("blk.{il}.ffn_gate_exps.weight"),
                    &[e as u64, ff as u64, n_exp as u64],
                    det_f32(&mut s, e * ff * n_exp, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.ffn_up_exps.weight"),
                    &[e as u64, ff as u64, n_exp as u64],
                    det_f32(&mut s, e * ff * n_exp, 0.1),
                );
                add(
                    &mut w,
                    format!("blk.{il}.ffn_down_exps.weight"),
                    &[ff as u64, e as u64, n_exp as u64],
                    det_f32(&mut s, ff * e * n_exp, 0.1),
                );
            }
        }
        w.to_bytes()
    }

    #[test]
    fn toy_qwen3moe_mixtral_and_deepseek2_prefill_equals_decode() {
        let tokens = [3u32, 11, 7, 25, 4];
        for arch in ["qwen3moe", "mixtral", "deepseek2"] {
            let path = std::env::temp_dir()
                .join(format!("rustico-m20-{arch}-{}.gguf", std::process::id()));
            std::fs::write(&path, build_toy_moe(arch)).unwrap();
            let model = GgufModel::open(&path).unwrap();
            let cfg = GeneralMoeConfig::from_header(model.header()).unwrap();
            cfg.validate_tensors(&model).unwrap();
            let mut cpu = GeneralMoeCpu::new(cfg, &model, 32, Some(2)).unwrap();
            let mut st_seq = cpu.new_state();
            let mut last_seq = Vec::new();
            for &tok in &tokens {
                last_seq = cpu.forward(&mut st_seq, &[tok], true).unwrap().unwrap();
            }
            let mut st_batch = cpu.new_state();
            let last_batch = cpu.forward(&mut st_batch, &tokens, true).unwrap().unwrap();
            let scale = last_seq.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = last_seq
                .iter()
                .zip(&last_batch)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0f32, f32::max);
            std::fs::remove_file(&path).unwrap();
            assert!(
                worst <= 1e-4,
                "{arch}: batch vs sequential worst rel err {worst}"
            );
        }
    }
}

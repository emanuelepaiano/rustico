//! Fast CPU forward for MiniCPM (and dense Llama-like) models: quantized GGUF matmuls via
//! [`FastMatrix`], multi-threaded GQA with F16 KV cache in RAM, NeoX RoPE (with LongRoPE factors),
//! and μP scaling (`embedding_scale`, `residual_scale`, `logit_scale`).

use std::time::Duration;

use rustico_backend::QTensor;
use rustico_gguf::{GgufModel, TensorInfo};
use rustico_model::minicpm::MiniCpmConfig;

use crate::fast::FastMatrix;
use crate::fast::matrix::{Activations, each};
use crate::kernels::experts::Out;
use crate::kernels::float;
use crate::reference::{Matrix, WeightError};
use crate::threads::{ThreadPool, physical_cores};

const SPIN: Duration = Duration::from_micros(300);

struct Layer<'m> {
    attn_norm: Vec<f32>,
    wq: FastMatrix<'m>,
    wk: FastMatrix<'m>,
    wv: FastMatrix<'m>,
    wo: FastMatrix<'m>,
    ffn_norm: Vec<f32>,
    wgate: FastMatrix<'m>,
    wup: FastMatrix<'m>,
    wdown: FastMatrix<'m>,
}

#[derive(Default)]
struct Work {
    acts: Activations,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    last: Vec<f32>,
    logits: Vec<f32>,
}

/// Per-sequence KV cache stored in F32 (`[layer][pos * n_head_kv * head_dim]`) for AVX-512/AVX2
/// FMA attention via [`float::dot`] and [`float::axpy`].
pub struct MiniCpmState {
    pub pos: usize,
    max_ctx: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl MiniCpmState {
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

pub struct MiniCpmCpu<'m> {
    cfg: MiniCpmConfig,
    ctx: usize,
    n_threads: usize,
    pool: ThreadPool,
    embd_rows: Matrix<'m>,
    output: FastMatrix<'m>,
    output_norm: Vec<f32>,
    rope_factors: Option<Vec<f32>>,
    layers: Vec<Layer<'m>>,
    work: Work,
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

impl<'m> MiniCpmCpu<'m> {
    pub fn new(
        cfg: MiniCpmConfig,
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
            "token_embd.weight",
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

        let rope_factors = if ctx > cfg.rope_orig_ctx && cfg.has_rope_factors_long {
            Some(load_vec(m, "rope_factors_long.weight")?)
        } else if cfg.has_rope_factors_short {
            Some(load_vec(m, "rope_factors_short.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(Layer {
                attn_norm: load_vec(m, &format!("blk.{il}.attn_norm.weight"))?,
                wq: load_matrix(m, &format!("blk.{il}.attn_q.weight"))?,
                wk: load_matrix(m, &format!("blk.{il}.attn_k.weight"))?,
                wv: load_matrix(m, &format!("blk.{il}.attn_v.weight"))?,
                wo: load_matrix(m, &format!("blk.{il}.attn_output.weight"))?,
                ffn_norm: load_vec(m, &format!("blk.{il}.ffn_norm.weight"))?,
                wgate: load_matrix(m, &format!("blk.{il}.ffn_gate.weight"))?,
                wup: load_matrix(m, &format!("blk.{il}.ffn_up.weight"))?,
                wdown: load_matrix(m, &format!("blk.{il}.ffn_down.weight"))?,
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
            rope_factors,
            layers,
            work: Work::default(),
        })
    }

    pub fn config(&self) -> &MiniCpmConfig {
        &self.cfg
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn threads(&self) -> usize {
        self.n_threads
    }

    pub fn new_state(&self) -> MiniCpmState {
        let kv_row = self.cfg.n_head_kv * self.cfg.head_dim;
        let cap = self.ctx * kv_row;
        MiniCpmState {
            pos: 0,
            max_ctx: self.ctx,
            k: (0..self.cfg.n_layer).map(|_| vec![0f32; cap]).collect(),
            v: (0..self.cfg.n_layer).map(|_| vec![0f32; cap]).collect(),
        }
    }

    /// Runs `tokens` starting at `st.pos`, advancing `st.pos` by `tokens.len()`.
    /// When `want_logits` is true, returns the logits of the last token.
    pub fn forward(
        &mut self,
        st: &mut MiniCpmState,
        tokens: &[u32],
        want_logits: bool,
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
        let cfg = &self.cfg;
        let (e, ff, nh, nkv, hd) = (
            cfg.n_embd,
            cfg.n_ff,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
        );
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let w = &mut self.work;
        w.x.resize(t * e, 0.0);
        w.h.resize(t * e, 0.0);
        w.q.resize(t * q_dim, 0.0);
        w.k.resize(t * kv_dim, 0.0);
        w.v.resize(t * kv_dim, 0.0);
        w.attn_out.resize(t * q_dim, 0.0);
        w.o.resize(t * e, 0.0);
        w.gate.resize(t * ff, 0.0);
        w.up.resize(t * ff, 0.0);

        // Embedding lookup + μP embedding_scale.
        for (i, &tok) in tokens.iter().enumerate() {
            let row = &mut w.x[i * e..(i + 1) * e];
            self.embd_rows.row(tok as usize, row)?;
            if cfg.embedding_scale != 1.0 {
                for v in row.iter_mut() {
                    *v *= cfg.embedding_scale;
                }
            }
        }

        let pos0 = st.pos;
        let half_rope = cfg.rope_dims / 2;
        let scale_attn = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv.max(1);

        for (il, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMSNorm
            for i in 0..t {
                float::rms_norm(
                    &w.x[i * e..(i + 1) * e],
                    Some(&layer.attn_norm),
                    cfg.rms_eps,
                    &mut w.h[i * e..(i + 1) * e],
                );
            }
            // 2. Q, K, V projections
            layer.wq.mul(&self.pool, &mut w.acts, &w.h, &mut w.q, t)?;
            layer.wk.mul(&self.pool, &mut w.acts, &w.h, &mut w.k, t)?;
            layer.wv.mul(&self.pool, &mut w.acts, &w.h, &mut w.v, t)?;

            // 3. NORM RoPE on Q and K
            for i in 0..t {
                let p = (pos0 + i) as f32;
                apply_rope_norm(
                    &mut w.q[i * q_dim..(i + 1) * q_dim],
                    nh,
                    hd,
                    half_rope,
                    p,
                    cfg.rope_freq_base,
                    self.rope_factors.as_deref(),
                );
                apply_rope_norm(
                    &mut w.k[i * kv_dim..(i + 1) * kv_dim],
                    nkv,
                    hd,
                    half_rope,
                    p,
                    cfg.rope_freq_base,
                    self.rope_factors.as_deref(),
                );
            }

            // 4. Store K, V in F32 KV cache
            let k_cache = &mut st.k[il];
            let v_cache = &mut st.v[il];
            k_cache[pos0 * kv_dim..(pos0 + t) * kv_dim].copy_from_slice(&w.k[..t * kv_dim]);
            v_cache[pos0 * kv_dim..(pos0 + t) * kv_dim].copy_from_slice(&w.v[..t * kv_dim]);

            // 5. Causal GQA attention using AVX-512/AVX2 FMA `float::dot` + `float::axpy`.
            let k_ref: &[f32] = k_cache;
            let v_ref: &[f32] = v_cache;
            let q_ref: &[f32] = &w.q;
            let out_ptr = Out(w.attn_out.as_mut_ptr());
            let total_jobs = t * nh;
            each(&self.pool, total_jobs, &|job| {
                let ti = job / nh;
                let h = job % nh;
                let kvh = h / group;
                let seq_len = pos0 + ti + 1;
                let qh = &q_ref[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd];
                let mut scores_stack = [0f32; 4096];
                let mut scores_heap = if seq_len > 4096 {
                    vec![0f32; seq_len]
                } else {
                    Vec::new()
                };
                let scores: &mut [f32] = if seq_len <= 4096 {
                    &mut scores_stack[..seq_len]
                } else {
                    &mut scores_heap
                };
                let mut max_s = f32::NEG_INFINITY;
                for (s, sc) in scores.iter_mut().enumerate() {
                    let koff = s * kv_dim + kvh * hd;
                    let val = float::dot(qh, &k_ref[koff..koff + hd]) * scale_attn;
                    *sc = val;
                    if val > max_s {
                        max_s = val;
                    }
                }
                let mut sum_e = 0f32;
                for sc in scores.iter_mut() {
                    let e_val = (*sc - max_s).exp();
                    *sc = e_val;
                    sum_e += e_val;
                }
                let inv = 1.0 / sum_e;
                let mut acc_stack = [0f32; 256];
                let mut acc_heap = if hd > 256 { vec![0f32; hd] } else { Vec::new() };
                let acc: &mut [f32] = if hd <= 256 {
                    &mut acc_stack[..hd]
                } else {
                    &mut acc_heap
                };
                for (s, &w_s) in scores.iter().enumerate() {
                    let p = w_s * inv;
                    if p != 0.0 {
                        let voff = s * kv_dim + kvh * hd;
                        float::axpy(p, &v_ref[voff..voff + hd], acc);
                    }
                }
                let dst_off = ti * q_dim + h * hd;
                // SAFETY: each `job = ti * nh + h` owns a disjoint `hd`-element slice of `attn_out`.
                unsafe {
                    std::ptr::copy_nonoverlapping(acc.as_ptr(), out_ptr.at(dst_off), hd);
                }
            });

            // 6. Output projection + residual_scale
            layer
                .wo
                .mul(&self.pool, &mut w.acts, &w.attn_out, &mut w.o, t)?;
            float::axpy(cfg.residual_scale, &w.o[..t * e], &mut w.x[..t * e]);

            // 7. FFN RMSNorm + SwiGLU + residual_scale
            for i in 0..t {
                float::rms_norm(
                    &w.x[i * e..(i + 1) * e],
                    Some(&layer.ffn_norm),
                    cfg.rms_eps,
                    &mut w.h[i * e..(i + 1) * e],
                );
            }
            layer
                .wgate
                .mul(&self.pool, &mut w.acts, &w.h, &mut w.gate, t)?;
            layer.wup.mul(&self.pool, &mut w.acts, &w.h, &mut w.up, t)?;
            float::swiglu(&mut w.gate[..t * ff], &w.up[..t * ff]);
            layer
                .wdown
                .mul(&self.pool, &mut w.acts, &w.gate, &mut w.o, t)?;
            float::axpy(cfg.residual_scale, &w.o[..t * e], &mut w.x[..t * e]);
        }

        st.pos += t;
        if !want_logits {
            return Ok(None);
        }

        w.last.resize(e, 0.0);
        float::rms_norm(
            &w.x[(t - 1) * e..t * e],
            Some(&self.output_norm),
            cfg.rms_eps,
            &mut w.last,
        );
        w.logits.resize(cfg.n_vocab, 0.0);
        self.output
            .mul(&self.pool, &mut w.acts, &w.last, &mut w.logits, 1)?;
        if cfg.logit_scale != 1.0 {
            let inv = 1.0 / cfg.logit_scale;
            for v in &mut w.logits {
                *v *= inv;
            }
        }
        Ok(Some(w.logits.clone()))
    }
}

fn apply_rope_norm(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    half: usize,
    pos: f32,
    freq_base: f32,
    factors: Option<&[f32]>,
) {
    let inv_dim = -2.0 / (2 * half) as f32;
    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let mut freq = freq_base.powf(i as f32 * inv_dim);
            if let Some(f) = factors {
                freq /= f[i];
            }
            let angle = pos * freq;
            let (s, c) = angle.sin_cos();
            // GGUF `minicpm` and `llama` permute Q/K weights to LLAMA_ROPE_TYPE_NORM (adjacent pairs).
            let a = head[2 * i];
            let b = head[2 * i + 1];
            head[2 * i] = a * c - b * s;
            head[2 * i + 1] = a * s + b * c;
        }
    }
}

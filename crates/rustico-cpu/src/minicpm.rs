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
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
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
                bq: load_vec_opt(m, &format!("blk.{il}.attn_q.bias"))?,
                bk: load_vec_opt(m, &format!("blk.{il}.attn_k.bias"))?,
                bv: load_vec_opt(m, &format!("blk.{il}.attn_v.bias"))?,
                q_norm: load_vec_opt(m, &format!("blk.{il}.attn_q_norm.weight"))?,
                k_norm: load_vec_opt(m, &format!("blk.{il}.attn_k_norm.weight"))?,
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
        self.forward_with_media(st, tokens, &[], want_logits)
    }

    pub fn forward_with_media(
        &mut self,
        st: &mut MiniCpmState,
        tokens: &[u32],
        media: &[rustico_model::qwen4exp::Media],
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
        for m in media {
            let lo = m.start.max(pos0);
            let hi = m.end().min(pos0 + t);
            if lo < hi {
                let dst_row = lo - pos0;
                let src_row = lo - m.start;
                let rows = hi - lo;
                w.x[dst_row * e..(dst_row + rows) * e]
                    .copy_from_slice(&m.embeds[src_row * e..(src_row + rows) * e]);
            }
        }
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
            // 2. Q, K, V projections (+ optional QKV bias for Qwen2 + optional per-head QK-norm for Qwen3)
            layer.wq.mul(&self.pool, &mut w.acts, &w.h, &mut w.q, t)?;
            layer.wk.mul(&self.pool, &mut w.acts, &w.h, &mut w.k, t)?;
            layer.wv.mul(&self.pool, &mut w.acts, &w.h, &mut w.v, t)?;
            if let Some(bq) = &layer.bq {
                add_bias(&mut w.q[..t * q_dim], bq, t);
            }
            if let Some(bk) = &layer.bk {
                add_bias(&mut w.k[..t * kv_dim], bk, t);
            }
            if let Some(bv) = &layer.bv {
                add_bias(&mut w.v[..t * kv_dim], bv, t);
            }
            if let Some(qn) = &layer.q_norm {
                rms_norm_heads(&mut w.q[..t * q_dim], t * nh, hd, qn, cfg.rms_eps);
            }
            if let Some(kn) = &layer.k_norm {
                rms_norm_heads(&mut w.k[..t * kv_dim], t * nkv, hd, kn, cfg.rms_eps);
            }

            // 3. RoPE (NORM for minicpm/llama, NeoX for qwen2/qwen3) on Q and K
            for i in 0..t {
                let p = (pos0 + i) as f32;
                apply_rope(
                    &mut w.q[i * q_dim..(i + 1) * q_dim],
                    nh,
                    hd,
                    half_rope,
                    p,
                    cfg.rope_freq_base,
                    self.rope_factors.as_deref(),
                    cfg.rope_neox,
                );
                apply_rope(
                    &mut w.k[i * kv_dim..(i + 1) * kv_dim],
                    nkv,
                    hd,
                    half_rope,
                    p,
                    cfg.rope_freq_base,
                    self.rope_factors.as_deref(),
                    cfg.rope_neox,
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
            if let Some(cv) = &self.control_vector {
                cv.apply_host(il, &mut w.x[..t * e]);
            }
            if let Some(cap) = &mut self.capture_last {
                cap.push(w.x[(t - 1) * e..t * e].to_vec());
            }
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

    /// Runs `tokens` and returns logits for **every** position (`tokens.len() * n_vocab`),
    /// for speculative verification.
    pub fn verify(
        &mut self,
        st: &mut MiniCpmState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, WeightError> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        self.forward(st, tokens, false)?;
        let e = self.cfg.n_embd;
        let w = &mut self.work;
        w.h.resize(t * e, 0.0);
        for i in 0..t {
            float::rms_norm(
                &w.x[i * e..(i + 1) * e],
                Some(&self.output_norm),
                self.cfg.rms_eps,
                &mut w.h[i * e..(i + 1) * e],
            );
        }
        let mut logits = vec![0f32; t * self.cfg.n_vocab];
        self.output
            .mul(&self.pool, &mut w.acts, &w.h[..t * e], &mut logits, t)?;
        if self.cfg.logit_scale != 1.0 {
            let inv = 1.0 / self.cfg.logit_scale;
            for v in &mut logits {
                *v *= inv;
            }
        }
        Ok(logits)
    }

    /// Runs `tokens` and returns the post-`output_norm` hidden state of the last token
    /// (for `/v1/embeddings` on compact dense models, M20 P4.4).
    pub fn forward_hidden(
        &mut self,
        st: &mut MiniCpmState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, WeightError> {
        self.forward(st, tokens, false)?;
        let e = self.cfg.n_embd;
        let t = tokens.len();
        let mut out = vec![0f32; e];
        if t > 0 {
            float::rms_norm(
                &self.work.x[(t - 1) * e..t * e],
                Some(&self.output_norm),
                self.cfg.rms_eps,
                &mut out,
            );
        }
        Ok(out)
    }
}

fn add_bias(buf: &mut [f32], bias: &[f32], rows: usize) {
    let dim = bias.len();
    for r in 0..rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

fn rms_norm_heads(buf: &mut [f32], n_heads: usize, hd: usize, w: &[f32], eps: f32) {
    let mut tmp = [0f32; 256];
    let mut tmp_heap = if hd > 256 { vec![0f32; hd] } else { Vec::new() };
    let scratch: &mut [f32] = if hd <= 256 {
        &mut tmp[..hd]
    } else {
        &mut tmp_heap
    };
    for h in 0..n_heads {
        let slice = &mut buf[h * hd..(h + 1) * hd];
        float::rms_norm(slice, Some(w), eps, scratch);
        slice.copy_from_slice(scratch);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_rope(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    half: usize,
    pos: f32,
    freq_base: f32,
    factors: Option<&[f32]>,
    neox: bool,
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
            if neox {
                let a = head[i];
                let b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            } else {
                // GGUF `minicpm` and `llama` permute Q/K weights to LLAMA_ROPE_TYPE_NORM (adjacent pairs).
                let a = head[2 * i];
                let b = head[2 * i + 1];
                head[2 * i] = a * c - b * s;
                head[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustico_gguf::{GgmlType, GgufModel, Value, writer::GgufWriter};
    use rustico_model::minicpm::MiniCpmConfig;

    fn f32_bytes(n: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s as i64 as f64) / (i64::MAX as f64)) as f32 * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn ones_bytes(n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    }

    fn make_toy_dense_gguf(arch: &str) -> Vec<u8> {
        let embd = 16usize;
        let n_head = 4usize;
        let n_kv = 2usize;
        let hd = 4usize;
        let ff = 32usize;
        let vocab = 12usize;
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", Value::String(arch.into()))
            .add_kv(format!("{arch}.block_count"), Value::U32(1))
            .add_kv(format!("{arch}.embedding_length"), Value::U32(embd as u32))
            .add_kv(format!("{arch}.feed_forward_length"), Value::U32(ff as u32))
            .add_kv(
                format!("{arch}.attention.head_count"),
                Value::U32(n_head as u32),
            )
            .add_kv(
                format!("{arch}.attention.head_count_kv"),
                Value::U32(n_kv as u32),
            )
            .add_kv(
                format!("{arch}.attention.key_length"),
                Value::U32(hd as u32),
            )
            .add_kv(
                format!("{arch}.attention.value_length"),
                Value::U32(hd as u32),
            )
            .add_kv(format!("{arch}.context_length"), Value::U32(64))
            .add_kv(
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                Value::F32(1e-5),
            )
            .add_kv(format!("{arch}.rope.freq_base"), Value::F32(10000.0))
            .add_kv(format!("{arch}.vocab_size"), Value::U32(vocab as u32));
        let add = |w: &mut GgufWriter, name: &str, dims: &[u64], data: Vec<u8>| {
            w.add_tensor(name, dims, GgmlType::F32, data).unwrap();
        };
        add(
            &mut w,
            "token_embd.weight",
            &[embd as u64, vocab as u64],
            f32_bytes(embd * vocab, 1, 0.2),
        );
        add(
            &mut w,
            "output_norm.weight",
            &[embd as u64],
            ones_bytes(embd),
        );
        add(
            &mut w,
            "output.weight",
            &[embd as u64, vocab as u64],
            f32_bytes(embd * vocab, 2, 0.2),
        );
        add(
            &mut w,
            "blk.0.attn_norm.weight",
            &[embd as u64],
            ones_bytes(embd),
        );
        add(
            &mut w,
            "blk.0.ffn_norm.weight",
            &[embd as u64],
            ones_bytes(embd),
        );
        add(
            &mut w,
            "blk.0.attn_q.weight",
            &[embd as u64, (n_head * hd) as u64],
            f32_bytes(embd * n_head * hd, 3, 0.15),
        );
        add(
            &mut w,
            "blk.0.attn_k.weight",
            &[embd as u64, (n_kv * hd) as u64],
            f32_bytes(embd * n_kv * hd, 4, 0.15),
        );
        add(
            &mut w,
            "blk.0.attn_v.weight",
            &[embd as u64, (n_kv * hd) as u64],
            f32_bytes(embd * n_kv * hd, 5, 0.15),
        );
        add(
            &mut w,
            "blk.0.attn_output.weight",
            &[(n_head * hd) as u64, embd as u64],
            f32_bytes(n_head * hd * embd, 6, 0.15),
        );
        add(
            &mut w,
            "blk.0.ffn_gate.weight",
            &[embd as u64, ff as u64],
            f32_bytes(embd * ff, 7, 0.15),
        );
        add(
            &mut w,
            "blk.0.ffn_up.weight",
            &[embd as u64, ff as u64],
            f32_bytes(embd * ff, 8, 0.15),
        );
        add(
            &mut w,
            "blk.0.ffn_down.weight",
            &[ff as u64, embd as u64],
            f32_bytes(ff * embd, 9, 0.15),
        );
        if arch == "qwen2" {
            add(
                &mut w,
                "blk.0.attn_q.bias",
                &[(n_head * hd) as u64],
                f32_bytes(n_head * hd, 10, 0.1),
            );
            add(
                &mut w,
                "blk.0.attn_k.bias",
                &[(n_kv * hd) as u64],
                f32_bytes(n_kv * hd, 11, 0.1),
            );
            add(
                &mut w,
                "blk.0.attn_v.bias",
                &[(n_kv * hd) as u64],
                f32_bytes(n_kv * hd, 12, 0.1),
            );
        }
        if arch == "qwen3" {
            add(
                &mut w,
                "blk.0.attn_q_norm.weight",
                &[hd as u64],
                ones_bytes(hd),
            );
            add(
                &mut w,
                "blk.0.attn_k_norm.weight",
                &[hd as u64],
                ones_bytes(hd),
            );
        }
        w.to_bytes()
    }

    #[test]
    fn toy_qwen2_and_qwen3_prefill_equals_decode_and_embeddings() {
        for arch in ["qwen2", "qwen3"] {
            let bytes = make_toy_dense_gguf(arch);
            let tmp = std::env::temp_dir().join(format!(
                "rustico_toy_dense_{arch}_{}.gguf",
                std::process::id()
            ));
            std::fs::write(&tmp, &bytes).unwrap();
            let gguf = GgufModel::open(&tmp).unwrap();
            let cfg = MiniCpmConfig::from_header(gguf.header()).unwrap();
            let mut m = MiniCpmCpu::new(cfg, &gguf, 32, Some(2)).unwrap();

            let prompt = [1u32, 3, 5, 7];
            let mut st_prefill = m.new_state();
            let logits_prefill = m.forward(&mut st_prefill, &prompt, true).unwrap().unwrap();

            let mut st_decode = m.new_state();
            let mut logits_decode = Vec::new();
            for (i, &tok) in prompt.iter().enumerate() {
                if let Some(l) = m
                    .forward(&mut st_decode, &[tok], i + 1 == prompt.len())
                    .unwrap()
                {
                    logits_decode = l;
                }
            }
            assert_eq!(logits_prefill.len(), logits_decode.len());
            let max_diff = logits_prefill
                .iter()
                .zip(&logits_decode)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "{arch}: prefill vs decode max_diff={max_diff}"
            );

            let mut st_emb = m.new_state();
            let emb = m.forward_hidden(&mut st_emb, &prompt).unwrap();
            assert_eq!(emb.len(), m.cfg.n_embd);
            assert!(emb.iter().all(|v| v.is_finite()));
            assert!(emb.iter().any(|&v| v.abs() > 1e-6));

            let _ = std::fs::remove_file(&tmp);
        }
    }
}

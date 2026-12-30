//! Universal GPU/CPU dense transformer engine (`minicpm`, `llama`, `qwen2`, `qwen3`).

use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgufModel;

use crate::minicpm::MiniCpmConfig;

use super::{
    DeviceScratch, UniversalError, add_bias_rows, apply_rope, axpy, gqa_attend, load_f32_opt,
    load_f32_tensor, load_matrix, rms_norm_inplace, rms_norm_rows, swiglu_inplace,
};

struct Layer<'m, B: Backend + 'm> {
    attn_norm: Vec<f32>,
    wq: B::Matrix<'m>,
    wk: B::Matrix<'m>,
    wv: B::Matrix<'m>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: B::Matrix<'m>,
    ffn_norm: Vec<f32>,
    wgate: B::Matrix<'m>,
    wup: B::Matrix<'m>,
    wdown: B::Matrix<'m>,
}

/// Per-sequence KV cache state for [`DenseGpu`].
#[derive(Clone)]
pub struct DenseState {
    pub pos: usize,
    pub max_ctx: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl DenseState {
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

pub struct DenseGpu<'m, B: Backend + 'm> {
    backend: B,
    cfg: MiniCpmConfig,
    ctx: usize,
    embd: B::Embedding<'m>,
    layers: Vec<Layer<'m, B>>,
    output_norm: Vec<f32>,
    output: B::Matrix<'m>,
    rope_factors_short: Option<Vec<f32>>,
    rope_factors_long: Option<Vec<f32>>,
    control_vector: Option<crate::ControlVector>,
    capture_last: Option<Vec<Vec<f32>>>,
    scratch: DeviceScratch<B>,
}

impl<'m, B: Backend + 'm> DenseGpu<'m, B> {
    pub fn new(
        backend: B,
        cfg: MiniCpmConfig,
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
        let rope_factors_short = load_f32_opt(m, "rope_factors_short.weight")?;
        let rope_factors_long = load_f32_opt(m, "rope_factors_long.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            layers.push(Layer {
                attn_norm: load_f32_tensor(m, &format!("blk.{i}.attn_norm.weight"))?,
                wq: load_matrix(&backend, m, &format!("blk.{i}.attn_q.weight"))?.0,
                wk: load_matrix(&backend, m, &format!("blk.{i}.attn_k.weight"))?.0,
                wv: load_matrix(&backend, m, &format!("blk.{i}.attn_v.weight"))?.0,
                bq: load_f32_opt(m, &format!("blk.{i}.attn_q.bias"))?,
                bk: load_f32_opt(m, &format!("blk.{i}.attn_k.bias"))?,
                bv: load_f32_opt(m, &format!("blk.{i}.attn_v.bias"))?,
                q_norm: load_f32_opt(m, &format!("blk.{i}.attn_q_norm.weight"))?,
                k_norm: load_f32_opt(m, &format!("blk.{i}.attn_k_norm.weight"))?,
                wo: load_matrix(&backend, m, &format!("blk.{i}.attn_output.weight"))?.0,
                ffn_norm: load_f32_tensor(m, &format!("blk.{i}.ffn_norm.weight"))?,
                wgate: load_matrix(&backend, m, &format!("blk.{i}.ffn_gate.weight"))?.0,
                wup: load_matrix(&backend, m, &format!("blk.{i}.ffn_up.weight"))?.0,
                wdown: load_matrix(&backend, m, &format!("blk.{i}.ffn_down.weight"))?.0,
            });
        }

        let max_in = cfg.n_embd.max(cfg.n_ff).max(cfg.n_head * cfg.head_dim);
        let max_out = max_in.max(cfg.n_vocab);
        let scratch = DeviceScratch::new(&backend, max_in, max_out)?;

        Ok(Self {
            backend,
            cfg,
            ctx,
            embd,
            layers,
            output_norm,
            output,
            rope_factors_short,
            rope_factors_long,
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

    pub fn cfg(&self) -> &MiniCpmConfig {
        &self.cfg
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn new_state(&self) -> DenseState {
        let kv_row = self.cfg.n_head_kv * self.cfg.head_dim;
        let cap = self.ctx * kv_row;
        DenseState {
            pos: 0,
            max_ctx: self.ctx,
            k: (0..self.cfg.n_layer).map(|_| vec![0f32; cap]).collect(),
            v: (0..self.cfg.n_layer).map(|_| vec![0f32; cap]).collect(),
        }
    }

    pub fn forward(
        &mut self,
        st: &mut DenseState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        self.forward_with_media(st, tokens, &[], want_logits)
    }

    pub fn forward_with_media(
        &mut self,
        st: &mut DenseState,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, UniversalError<B::Error>> {
        let hidden = self.run_layers(st, tokens, media)?;
        if !want_logits || tokens.is_empty() {
            return Ok(None);
        }
        let e = self.cfg.n_embd;
        let mut last = vec![0f32; e];
        rms_norm_rows(
            &hidden[(tokens.len() - 1) * e..tokens.len() * e],
            Some(&self.output_norm),
            self.cfg.rms_eps,
            &mut last,
            e,
        );
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.scratch
            .matmul(&self.backend, &self.output, &last, &mut logits, 1)?;
        if self.cfg.logit_scale != 1.0 {
            let s = self.cfg.logit_scale;
            for v in &mut logits {
                *v *= s;
            }
        }
        Ok(Some(logits))
    }

    pub fn verify(
        &mut self,
        st: &mut DenseState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        let hidden = self.run_layers(st, tokens, &[])?;
        let e = self.cfg.n_embd;
        let mut normed = vec![0f32; t * e];
        rms_norm_rows(
            &hidden,
            Some(&self.output_norm),
            self.cfg.rms_eps,
            &mut normed,
            e,
        );
        let mut logits = vec![0f32; t * self.cfg.n_vocab];
        self.scratch
            .matmul(&self.backend, &self.output, &normed, &mut logits, t)?;
        if self.cfg.logit_scale != 1.0 {
            let s = self.cfg.logit_scale;
            for v in &mut logits {
                *v *= s;
            }
        }
        Ok(logits)
    }

    pub fn forward_hidden(
        &mut self,
        st: &mut DenseState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        let hidden = self.run_layers(st, tokens, &[])?;
        let e = self.cfg.n_embd;
        let mut out = vec![0f32; e];
        if !tokens.is_empty() {
            rms_norm_rows(
                &hidden[(tokens.len() - 1) * e..tokens.len() * e],
                Some(&self.output_norm),
                self.cfg.rms_eps,
                &mut out,
                e,
            );
        }
        Ok(out)
    }

    fn run_layers(
        &mut self,
        st: &mut DenseState,
        tokens: &[u32],
        media: &[crate::qwen4exp::Media],
    ) -> Result<Vec<f32>, UniversalError<B::Error>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        if st.pos + t > st.max_ctx {
            return Err(UniversalError::ContextFull {
                pos: st.pos,
                add: t,
                max_ctx: st.max_ctx,
            });
        }
        let e = self.cfg.n_embd;
        let ff = self.cfg.n_ff;
        let nh = self.cfg.n_head;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let res_scale = self.cfg.residual_scale;

        let mut x = vec![0f32; t * e];
        self.scratch
            .embed(&self.backend, &self.embd, tokens, &mut x)?;
        if self.cfg.embedding_scale != 1.0 {
            let s = self.cfg.embedding_scale;
            for v in &mut x {
                *v *= s;
            }
        }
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
        let mut q = vec![0f32; t * q_dim];
        let mut k = vec![0f32; t * kv_dim];
        let mut v = vec![0f32; t * kv_dim];
        let mut attn = vec![0f32; t * q_dim];
        let mut o = vec![0f32; t * e];
        let mut g = vec![0f32; t * ff];
        let mut u = vec![0f32; t * ff];

        let factors = if st.pos + t > self.cfg.rope_orig_ctx {
            self.rope_factors_long
                .as_deref()
                .or(self.rope_factors_short.as_deref())
        } else {
            self.rope_factors_short.as_deref()
        };

        for il in 0..self.cfg.n_layer {
            let l = &self.layers[il];
            rms_norm_rows(&x, Some(&l.attn_norm), self.cfg.rms_eps, &mut h, e);

            self.scratch.matmul(&self.backend, &l.wq, &h, &mut q, t)?;
            self.scratch.matmul(&self.backend, &l.wk, &h, &mut k, t)?;
            self.scratch.matmul(&self.backend, &l.wv, &h, &mut v, t)?;
            if let Some(b) = &l.bq {
                add_bias_rows(&mut q, b, t);
            }
            if let Some(b) = &l.bk {
                add_bias_rows(&mut k, b, t);
            }
            if let Some(b) = &l.bv {
                add_bias_rows(&mut v, b, t);
            }
            if let Some(qn) = &l.q_norm {
                rms_norm_inplace(&mut q, Some(qn), self.cfg.rms_eps, hd);
            }
            if let Some(kn) = &l.k_norm {
                rms_norm_inplace(&mut k, Some(kn), self.cfg.rms_eps, hd);
            }

            let kc = &mut st.k[il];
            let vc = &mut st.v[il];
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
                        factors,
                        false,
                    );
                    super::apply_mrope_neox(
                        kt,
                        nkv,
                        hd,
                        self.cfg.rope_dims,
                        thw,
                        mrope_sec,
                        self.cfg.rope_freq_base,
                        factors,
                        false,
                    );
                } else {
                    apply_rope(
                        qt,
                        nh,
                        hd,
                        self.cfg.rope_dims,
                        pos as f32,
                        self.cfg.rope_freq_base,
                        factors,
                        self.cfg.rope_neox,
                    );
                    apply_rope(
                        kt,
                        nkv,
                        hd,
                        self.cfg.rope_dims,
                        pos as f32,
                        self.cfg.rope_freq_base,
                        factors,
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
                    hd,
                    scale,
                    None,
                );
            }

            self.scratch
                .matmul(&self.backend, &l.wo, &attn, &mut o, t)?;
            axpy(res_scale, &o, &mut x);

            rms_norm_rows(&x, Some(&l.ffn_norm), self.cfg.rms_eps, &mut h, e);
            self.scratch
                .matmul(&self.backend, &l.wgate, &h, &mut g, t)?;
            self.scratch.matmul(&self.backend, &l.wup, &h, &mut u, t)?;
            swiglu_inplace(&mut g, &u);
            self.scratch
                .matmul(&self.backend, &l.wdown, &g, &mut o, t)?;
            axpy(res_scale, &o, &mut x);
            if let Some(cv) = &self.control_vector {
                cv.apply_host(il, &mut x);
            }
            if let Some(cap) = &mut self.capture_last {
                cap.push(x[(t - 1) * e..t * e].to_vec());
            }
        }

        st.pos += t;
        Ok(x)
    }
}

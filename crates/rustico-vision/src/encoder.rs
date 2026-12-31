//! Reference CPU encoder (f32): the Qwen3-VL vision tower and merger, after
//! `tools/mtmd/models/qwen3vl.cpp` (llama.cpp, MIT). Slow and simple on purpose: it is the
//! correctness reference for the GPU encoder.

use rustico_gguf::{GgmlType, GgufFile};

use crate::{PreprocessedImage, Projector, VisionConfig};

#[derive(Debug, thiserror::Error)]
pub enum EncoderError {
    #[error("missing tensor {0}")]
    Missing(String),
    #[error("tensor {name}: expected {want} values, found {got}")]
    Shape {
        name: String,
        want: usize,
        got: usize,
    },
    #[error("tensor {0}: type {1:?} is not supported")]
    Type(String, GgmlType),
    #[error("image is {w}×{h}: both sides must be multiples of {align}")]
    Size { w: usize, h: usize, align: usize },
}

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    qkv: (Vec<f32>, Vec<f32>),
    out: (Vec<f32>, Vec<f32>),
    ls1: Option<Vec<f32>>,
    ls2: Option<Vec<f32>>,
    gate: Option<(Vec<f32>, Vec<f32>)>,
    up: (Vec<f32>, Vec<f32>),
    down: (Vec<f32>, Vec<f32>),
}

struct Resampler {
    num_query: usize,
    query: Vec<f32>,
    kv_proj: Vec<f32>,
    ln_q: (Vec<f32>, Vec<f32>),
    ln_kv: (Vec<f32>, Vec<f32>),
    attn_q: (Vec<f32>, Vec<f32>),
    attn_k: (Vec<f32>, Vec<f32>),
    attn_v: (Vec<f32>, Vec<f32>),
    attn_o: (Vec<f32>, Vec<f32>),
    ln_post: (Vec<f32>, Vec<f32>),
    proj: Vec<f32>,
}

/// All weights as f32 (the file has BF16 matrices): about 1.8 GB for the Qwen4 tower,
/// ~1.3 GB for Inkling 2.
pub struct VisionEncoder {
    cfg: VisionConfig,
    /// `patch_embd.weight` (+ `patch_embd.weight.1` for Qwen3-VL / Qwen2-VL).
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    pos: Vec<f32>,
    /// Pre-summed `v.class_embd + v.class_position_embd.weight` for `Inkling2V`.
    cls: Option<Vec<f32>>,
    pre_ln: Option<(Vec<f32>, Vec<f32>)>,
    blocks: Vec<Block>,
    post_ln: Option<(Vec<f32>, Vec<f32>)>,
    mm_input_norm: Option<(Vec<f32>, Vec<f32>)>,
    mm_patch_merger: Option<Vec<f32>>,
    img_break: Option<Vec<f32>>,
    resampler: Option<Resampler>,
    mm0: (Vec<f32>, Vec<f32>),
    mm2: (Vec<f32>, Vec<f32>),
}

fn load(f: &GgufFile, name: &str, want: usize) -> Result<Vec<f32>, EncoderError> {
    let t = f
        .header
        .tensor(name)
        .ok_or_else(|| EncoderError::Missing(name.to_string()))?;
    let n = t.n_elements() as usize;
    if n != want {
        return Err(EncoderError::Shape {
            name: name.to_string(),
            want,
            got: n,
        });
    }
    let mut out = vec![0f32; n];
    match t.ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(f.tensor_data(t).chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::BF16 | GgmlType::F16 => {
            rustico_quant::dequantize(t.ty, f.tensor_data(t), &mut out)
                .map_err(|_| EncoderError::Type(name.to_string(), t.ty))?;
        }
        ty => return Err(EncoderError::Type(name.to_string(), ty)),
    }
    Ok(out)
}

fn load_opt(f: &GgufFile, name: &str, want: usize) -> Result<Option<Vec<f32>>, EncoderError> {
    if f.header.tensor(name).is_none() {
        return Ok(None);
    }
    load(f, name, want).map(Some)
}

impl VisionEncoder {
    pub fn load(f: &GgufFile, cfg: &VisionConfig) -> Result<Self, EncoderError> {
        let (e, ff) = (cfg.n_embd, cfg.n_ff);
        let p = cfg.patch_size;
        let pn = 3 * p * p * e;
        let mut patch_w = load(f, "v.patch_embd.weight", pn)?;
        if matches!(
            cfg.projector,
            Projector::Qwen3Vl | Projector::Qwen2Vl | Projector::Qwen25Vl
        ) {
            for (a, b) in patch_w
                .iter_mut()
                .zip(load(f, "v.patch_embd.weight.1", pn)?)
            {
                *a += b;
            }
        }
        let patch_b = load_opt(f, "v.patch_embd.bias", e)?.unwrap_or_else(|| vec![0.0; e]);
        let pair = |w: &str, b: &str, n_in: usize, n_out: usize| -> Result<_, EncoderError> {
            let bw = load_opt(f, b, n_out)?.unwrap_or_else(|| vec![0.0; n_out]);
            Ok((load(f, w, n_in * n_out)?, bw))
        };
        let norm = |w: &str, b: &str| -> Result<_, EncoderError> {
            let bw = load_opt(f, b, e)?.unwrap_or_else(|| vec![0.0; e]);
            Ok((load(f, w, e)?, bw))
        };
        let cls = if cfg.projector == Projector::Inkling2V {
            let mut c = load(f, "v.class_embd", e)?;
            let cp = load(f, "v.class_position_embd.weight", e)?;
            for (a, b) in c.iter_mut().zip(&cp) {
                *a += b;
            }
            Some(c)
        } else {
            None
        };
        let pre_ln = if f.header.tensor("v.pre_ln.weight").is_some() {
            Some(norm("v.pre_ln.weight", "v.pre_ln.bias")?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let n = |s: &str| format!("v.blk.{i}.{s}");
            let qkv = if f.header.tensor(&n("attn_qkv.weight")).is_some() {
                pair(&n("attn_qkv.weight"), &n("attn_qkv.bias"), e, 3 * e)?
            } else {
                let (qw, qb) = pair(&n("attn_q.weight"), &n("attn_q.bias"), e, e)?;
                let (kw, kb) = pair(&n("attn_k.weight"), &n("attn_k.bias"), e, e)?;
                let (vw, vb) = pair(&n("attn_v.weight"), &n("attn_v.bias"), e, e)?;
                let mut w = Vec::with_capacity(3 * e * e);
                w.extend_from_slice(&qw);
                w.extend_from_slice(&kw);
                w.extend_from_slice(&vw);
                let mut b = Vec::with_capacity(3 * e);
                b.extend_from_slice(&qb);
                b.extend_from_slice(&kb);
                b.extend_from_slice(&vb);
                (w, b)
            };
            let gate = if f.header.tensor(&n("ffn_gate.weight")).is_some() {
                Some(pair(&n("ffn_gate.weight"), &n("ffn_gate.bias"), e, ff)?)
            } else {
                None
            };
            blocks.push(Block {
                ln1: norm(&n("ln1.weight"), &n("ln1.bias"))?,
                ln2: norm(&n("ln2.weight"), &n("ln2.bias"))?,
                qkv,
                out: pair(&n("attn_out.weight"), &n("attn_out.bias"), e, e)?,
                ls1: load_opt(f, &n("ls1.weight"), e)?,
                ls2: load_opt(f, &n("ls2.weight"), e)?,
                gate,
                up: pair(&n("ffn_up.weight"), &n("ffn_up.bias"), e, ff)?,
                down: pair(&n("ffn_down.weight"), &n("ffn_down.bias"), ff, e)?,
            });
        }
        let post_ln = if f.header.tensor("v.post_ln.weight").is_some() {
            Some(norm("v.post_ln.weight", "v.post_ln.bias")?)
        } else {
            None
        };
        let m = cfg.merge * cfg.merge * e;
        let mm_input_norm = if f.header.tensor("mm.input_norm.weight").is_some() {
            let dim = if cfg.projector == Projector::Pixtral {
                e
            } else {
                m
            };
            let w = load(f, "mm.input_norm.weight", dim)?;
            let b = load_opt(f, "mm.input_norm.bias", dim)?.unwrap_or_else(|| vec![0.0; dim]);
            Some((w, b))
        } else {
            None
        };
        let mm_patch_merger = load_opt(f, "mm.patch_merger.weight", m * e)?;
        let img_break = load_opt(f, "v.token_embd.img_break", cfg.proj_dim)?;
        let resampler = if cfg.projector == Projector::MiniCpmV
            && f.header.tensor("resampler.query").is_some()
        {
            let qt = f
                .header
                .tensor("resampler.query")
                .ok_or_else(|| EncoderError::Missing("resampler.query".into()))?;
            let pd = cfg.proj_dim;
            let num_query = (qt.n_elements() as usize) / pd;
            let r_norm = |s: &str| -> Result<_, EncoderError> {
                let w = load(f, &format!("resampler.ln_{s}.weight"), pd)?;
                let b = load_opt(f, &format!("resampler.ln_{s}.bias"), pd)?
                    .unwrap_or_else(|| vec![0.0; pd]);
                Ok((w, b))
            };
            let r_attn = |s: &str| -> Result<_, EncoderError> {
                pair(
                    &format!("resampler.attn.{s}.weight"),
                    &format!("resampler.attn.{s}.bias"),
                    pd,
                    pd,
                )
            };
            Some(Resampler {
                num_query,
                query: load(f, "resampler.query", num_query * pd)?,
                kv_proj: load(f, "resampler.kv.weight", e * pd)?,
                ln_q: r_norm("q")?,
                ln_kv: r_norm("kv")?,
                attn_q: r_attn("q")?,
                attn_k: r_attn("k")?,
                attn_v: r_attn("v")?,
                attn_o: r_attn("out")?,
                ln_post: r_norm("post")?,
                proj: load(f, "resampler.proj.weight", pd * pd)?,
            })
        } else {
            None
        };
        let (mm0, mm2) = match cfg.projector {
            Projector::Qwen3Vl => (
                pair("mm.0.weight", "mm.0.bias", m, m)?,
                pair("mm.2.weight", "mm.2.bias", m, cfg.proj_dim)?,
            ),
            Projector::Qwen2Vl | Projector::Qwen25Vl => (
                pair("mm.0.weight", "mm.0.bias", m, m)?,
                pair("mm.1.weight", "mm.1.bias", m, cfg.proj_dim)?,
            ),
            Projector::Inkling2V | Projector::Lfm2V => {
                let mid = f
                    .header
                    .tensor("mm.1.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map_or(m, |v| v as usize);
                (
                    pair("mm.1.weight", "mm.1.bias", m, mid)?,
                    pair("mm.2.weight", "mm.2.bias", mid, cfg.proj_dim)?,
                )
            }
            Projector::Pixtral => {
                let in_dim = if mm_patch_merger.is_some() { e } else { m };
                let mid = f
                    .header
                    .tensor("mm.1.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map_or(cfg.proj_dim, |v| v as usize);
                (
                    pair("mm.1.weight", "mm.1.bias", in_dim, mid)?,
                    pair("mm.2.weight", "mm.2.bias", mid, cfg.proj_dim)?,
                )
            }
            Projector::MiniCpmV => {
                if resampler.is_some() {
                    ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()))
                } else {
                    let mid = f
                        .header
                        .tensor("mm.0.weight")
                        .and_then(|t| t.dims.get(1).copied())
                        .map_or(m, |v| v as usize);
                    (
                        pair("mm.0.weight", "mm.0.bias", m, mid)?,
                        pair("mm.2.weight", "mm.2.bias", mid, cfg.proj_dim)?,
                    )
                }
            }
        };
        let pos = if cfg.n_pos_side > 0 {
            load(
                f,
                "v.position_embd.weight",
                e * cfg.n_pos_side * cfg.n_pos_side,
            )?
        } else {
            Vec::new()
        };
        Ok(Self {
            cfg: cfg.clone(),
            patch_w,
            patch_b,
            pos,
            cls,
            pre_ln,
            blocks,
            post_ln,
            mm_input_norm,
            mm_patch_merger,
            img_break,
            resampler,
            mm0,
            mm2,
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Encode a preprocessed image: `n_tokens × proj_dim` embeddings for the LLM.
    pub fn encode(&self, img: &PreprocessedImage) -> Result<Vec<f32>, EncoderError> {
        self.encode_traced(img, &mut |_, _| {})
    }

    /// [`Self::encode`] calling `trace(name, values)` after the embedding (`inp_pos_emb`), every
    /// block (`layer_out-N`) and at the end (`out`), to compare with llama.cpp's graph.
    pub fn encode_traced(
        &self,
        img: &PreprocessedImage,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>, EncoderError> {
        let c = &self.cfg;
        let (p, e, m) = (c.patch_size, c.n_embd, c.merge);
        if img.w % c.align() != 0 || img.h % c.align() != 0 || img.w == 0 || img.h == 0 {
            return Err(EncoderError::Size {
                w: img.w,
                h: img.h,
                align: c.align(),
            });
        }
        let (nx, ny) = (img.w / p, img.h / p);
        let n_patches = nx * ny;
        let is_ink = c.projector == Projector::Inkling2V;
        let is_row_major = matches!(
            c.projector,
            Projector::Inkling2V | Projector::Lfm2V | Projector::MiniCpmV | Projector::Pixtral
        );

        let coords: Vec<(usize, usize)> = if is_row_major {
            (0..ny)
                .flat_map(|py| (0..nx).map(move |px| (py, px)))
                .collect()
        } else {
            token_coords(nx, ny, m)
        };

        // Patch embedding + bias + optional interpolated position embedding.
        let pos = if self.pos.is_empty() {
            Vec::new()
        } else if is_row_major {
            interpolated_positions_half_pixel(&self.pos, c.n_pos_side, e, nx, ny)
        } else {
            interpolated_positions(&self.pos, c.n_pos_side, e, nx, ny)
        };
        let n_cls = usize::from(self.cls.is_some());
        let n = n_patches + n_cls;
        let mut x = vec![0f32; n * e];
        if let Some(cls) = &self.cls {
            x[..e].copy_from_slice(cls);
        }
        let plane = img.w * img.h;
        par_chunks(&mut x[n_cls * e..], e, |t, row| {
            let (py, px) = coords[t];
            let mut patch = vec![0f32; 3 * p * p];
            for ch in 0..3 {
                for ky in 0..p {
                    let src = &img.data[ch * plane + (py * p + ky) * img.w + px * p..][..p];
                    patch[(ch * p + ky) * p..][..p].copy_from_slice(src);
                }
            }
            for (o, r) in row.iter_mut().enumerate() {
                let w = &self.patch_w[o * 3 * p * p..][..3 * p * p];
                let p_add = if pos.is_empty() {
                    0.0
                } else {
                    pos[(py * nx + px) * e + o]
                };
                *r = dot(w, &patch) + self.patch_b[o] + p_add;
            }
        });

        let hd = c.head_dim();
        let half = hd / 2;
        let use_rope = !matches!(c.projector, Projector::Lfm2V | Projector::MiniCpmV);
        let rope_adjacent = matches!(c.projector, Projector::Inkling2V | Projector::Pixtral);
        let rope = if !use_rope {
            Vec::new()
        } else if is_ink {
            rope_table_inkling2v(nx, ny, hd)
        } else if c.projector == Projector::Pixtral {
            rope_table_pixtral(nx, ny, hd)
        } else {
            rope_table(&coords, hd)
        };
        let is_rms = matches!(c.projector, Projector::Qwen25Vl | Projector::Pixtral);
        let norm_fn = |inp: &[f32], wb: &(Vec<f32>, Vec<f32>), out: &mut [f32]| {
            if is_rms {
                rms_norm_rows(inp, &wb.0, e, c.eps, out);
            } else {
                layer_norm(inp, wb, e, c.eps, out);
            }
        };
        let win_id: Option<Vec<usize>> = if c.n_wa_pattern > 0 && !is_ink {
            let win = (112 / p).max(1);
            let nwx = nx.div_ceil(win);
            Some(
                coords
                    .iter()
                    .map(|&(py, px)| (py / win) * nwx + (px / win))
                    .collect(),
            )
        } else {
            None
        };

        trace("inp_pos_emb", &x);
        let mut cur = vec![0f32; n * e];
        if let Some(pre) = &self.pre_ln {
            norm_fn(&x, pre, &mut cur);
            x.copy_from_slice(&cur);
        }
        let act = if is_ink { gelu_erf } else { gelu };
        for (li, b) in self.blocks.iter().enumerate() {
            // Attention.
            norm_fn(&x, &b.ln1, &mut cur);
            let mut qkv = vec![0f32; n * 3 * e];
            linear(&cur, &b.qkv.0, &b.qkv.1, e, 3 * e, &mut qkv);
            if use_rope {
                for t in 0..n {
                    for part in 0..2 {
                        for h in 0..c.n_head {
                            let v = &mut qkv[t * 3 * e + part * e + h * hd..][..hd];
                            for i in 0..half {
                                let (cs, sn) =
                                    (rope[(t * half + i) * 2], rope[(t * half + i) * 2 + 1]);
                                if rope_adjacent {
                                    let (a, bb) = (v[2 * i], v[2 * i + 1]);
                                    v[2 * i] = a * cs - bb * sn;
                                    v[2 * i + 1] = a * sn + bb * cs;
                                } else {
                                    let (a, bb) = (v[i], v[i + half]);
                                    v[i] = a * cs - bb * sn;
                                    v[i + half] = a * sn + bb * cs;
                                }
                            }
                        }
                    }
                }
            }
            let use_win = win_id
                .as_deref()
                .filter(|_| c.n_wa_pattern > 0 && (li + 1) % c.n_wa_pattern != 0);
            let ctx = attention_windowed(&qkv, n, c.n_head, hd, use_win);
            let mut proj = vec![0f32; n * e];
            linear(&ctx, &b.out.0, &b.out.1, e, e, &mut proj);
            if let Some(ls1) = &b.ls1 {
                for row in proj.chunks_exact_mut(e) {
                    for (v, &s) in row.iter_mut().zip(ls1) {
                        *v *= s;
                    }
                }
            }
            for (a, b) in x.iter_mut().zip(&proj) {
                *a += b;
            }
            // Feed-forward.
            norm_fn(&x, &b.ln2, &mut cur);
            let mut h = vec![0f32; n * c.n_ff];
            linear(&cur, &b.up.0, &b.up.1, e, c.n_ff, &mut h);
            if let Some(gate) = &b.gate {
                let mut g = vec![0f32; n * c.n_ff];
                linear(&cur, &gate.0, &gate.1, e, c.n_ff, &mut g);
                for (hv, &gv) in h.iter_mut().zip(&g) {
                    *hv *= gv / (1.0 + (-gv).exp());
                }
            } else {
                h.iter_mut().for_each(|v| *v = act(*v));
            }
            linear(&h, &b.down.0, &b.down.1, c.n_ff, e, &mut proj);
            if let Some(ls2) = &b.ls2 {
                for row in proj.chunks_exact_mut(e) {
                    for (v, &s) in row.iter_mut().zip(ls2) {
                        *v *= s;
                    }
                }
            }
            for (a, b) in x.iter_mut().zip(&proj) {
                *a += b;
            }
            trace(&format!("layer_out-{li}"), &x);
        }

        if let Some(post) = &self.post_ln {
            norm_fn(&x, post, &mut cur);
        } else {
            cur.copy_from_slice(&x);
        }
        if let Some(res) = &self.resampler {
            let out = run_resampler(res, &cur[n_cls * e..], nx, ny, e, c.proj_dim, c.eps);
            trace("out", &out);
            return Ok(out);
        }
        // Merge m×m neighbours.
        let me = m * m * e;
        let nt = n_patches / (m * m);
        let mut proj_in = if is_row_major && m > 1 {
            let mut patches = cur[n_cls * e..].to_vec();
            if c.projector == Projector::Pixtral
                && let Some(norm) = &self.mm_input_norm
            {
                let mut normed = vec![0f32; patches.len()];
                rms_norm_rows(&patches, &norm.0, e, c.eps, &mut normed);
                patches = normed;
            }
            let mut buf = vec![0f32; nt * me];
            let (gx, gy) = (nx / m, ny / m);
            for ty in 0..gy {
                for tx in 0..gx {
                    let dst_tok = ty * gx + tx;
                    for dy in 0..m {
                        for dx in 0..m {
                            let src_tok = (ty * m + dy) * nx + (tx * m + dx);
                            let dst_off = dst_tok * me + (dy * m + dx) * e;
                            buf[dst_off..dst_off + e]
                                .copy_from_slice(&patches[src_tok * e..(src_tok + 1) * e]);
                        }
                    }
                }
            }
            if let Some(pm) = &self.mm_patch_merger {
                let mut out_pm = vec![0f32; nt * e];
                linear(&buf, pm, &vec![0.0; e], me, e, &mut out_pm);
                out_pm
            } else {
                buf
            }
        } else if is_row_major {
            cur[n_cls * e..].to_vec()
        } else {
            cur
        };
        if c.projector == Projector::Lfm2V
            && let Some(norm) = &self.mm_input_norm
        {
            let mut normed = vec![0f32; proj_in.len()];
            layer_norm(&proj_in, norm, me, 1e-5, &mut normed);
            proj_in = normed;
        }
        let in_dim = proj_in.len() / nt;
        let mid_dim = self.mm0.1.len();
        let mut h = vec![0f32; nt * mid_dim];
        linear(&proj_in, &self.mm0.0, &self.mm0.1, in_dim, mid_dim, &mut h);
        h.iter_mut().for_each(|v| *v = act(*v));
        let mut out = vec![0f32; nt * c.proj_dim];
        linear(&h, &self.mm2.0, &self.mm2.1, mid_dim, c.proj_dim, &mut out);
        if let Some(brk) = &self.img_break {
            let (gx, gy) = (nx / m, ny / m);
            let mut with_brk = Vec::with_capacity((nt + gy.saturating_sub(1)) * c.proj_dim);
            for ty in 0..gy {
                let row_start = ty * gx * c.proj_dim;
                with_brk.extend_from_slice(&out[row_start..row_start + gx * c.proj_dim]);
                if ty + 1 < gy {
                    with_brk.extend_from_slice(brk);
                }
            }
            out = with_brk;
        }
        trace("out", &out);
        Ok(out)
    }
}

/// Token order of the LLM: merge block `(ty, tx)`, then `dy`, then `dx`; `(y, x)` of each patch.
pub fn token_coords(nx: usize, ny: usize, m: usize) -> Vec<(usize, usize)> {
    let mut coords = Vec::with_capacity(nx * ny);
    for ty in 0..ny / m {
        for tx in 0..nx / m {
            for dy in 0..m {
                for dx in 0..m {
                    coords.push((ty * m + dy, tx * m + dx));
                }
            }
        }
    }
    coords
}

/// `(cos, sin)` of every rotated pair of every token (`hd / 2` pairs: the first half driven by
/// `y`, the second by `x`), flattened.
pub fn rope_table(coords: &[(usize, usize)], hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let sect = half / 2;
    let theta_scale = 10000f32.powf(-2.0 / half as f32);
    coords
        .iter()
        .flat_map(|&(y, xx)| {
            (0..half).flat_map(move |i| {
                let (pos, k) = if i < sect { (y, i) } else { (xx, i - sect) };
                let th = pos as f32 * theta_scale.powi(k as i32);
                [th.cos(), th.sin()]
            })
        })
        .collect()
}

/// `(cos, sin)` for Pixtral 2D RoPE (`build_rope_2d` with `pos_h`, `pos_w`, `interleave_freq = true`).
fn rope_table_pixtral(nx: usize, ny: usize, hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let sect = half / 2;
    let theta = 10000f32;
    let theta_scale = theta.powf(-2.0 / half as f32);
    let odd_scale = theta.powf(-2.0 / hd as f32);
    let mut out = Vec::with_capacity(nx * ny * half * 2);
    for y in 0..ny {
        for x in 0..nx {
            for i in 0..half {
                let th = if i < sect {
                    y as f32 * theta_scale.powi(i as i32)
                } else {
                    x as f32 * odd_scale * theta_scale.powi((i - sect) as i32)
                };
                out.push(th.cos());
                out.push(th.sin());
            }
        }
    }
    out
}

/// Perceiver Resampler projector for MiniCPM-V (`mtmd_graph_minicpmv`).
fn run_resampler(
    r: &Resampler,
    embd: &[f32],
    nx: usize,
    ny: usize,
    e: usize,
    pd: usize,
    eps: f32,
) -> Vec<f32> {
    let n_pos = nx * ny;
    let nq = r.num_query;
    let mut v_raw = vec![0f32; n_pos * pd];
    linear(embd, &r.kv_proj, &vec![0.0; pd], e, pd, &mut v_raw);
    let mut q_norm = vec![0f32; nq * pd];
    let mut v_norm = vec![0f32; n_pos * pd];
    layer_norm(&r.query, &r.ln_q, pd, eps, &mut q_norm);
    layer_norm(&v_raw, &r.ln_kv, pd, eps, &mut v_norm);

    // 2D sinusoidal position embedding added to K: [sin(x*w), cos(x*w), sin(y*w), cos(y*w)]
    let qdim = pd / 4;
    let omega: Vec<f32> = (0..qdim)
        .map(|i| 1.0 / 10000f32.powf(i as f32 / qdim as f32))
        .collect();
    let mut k_in = v_norm.clone();
    for y in 0..ny {
        for x in 0..nx {
            let row = &mut k_in[(y * nx + x) * pd..][..pd];
            for i in 0..qdim {
                let tx = x as f32 * omega[i];
                let ty = y as f32 * omega[i];
                row[i] += tx.sin();
                row[qdim + i] += tx.cos();
                row[2 * qdim + i] += ty.sin();
                row[3 * qdim + i] += ty.cos();
            }
        }
    }

    let mut q_proj = vec![0f32; nq * pd];
    let mut k_proj = vec![0f32; n_pos * pd];
    let mut v_proj = vec![0f32; n_pos * pd];
    linear(&q_norm, &r.attn_q.0, &r.attn_q.1, pd, pd, &mut q_proj);
    linear(&k_in, &r.attn_k.0, &r.attn_k.1, pd, pd, &mut k_proj);
    linear(&v_norm, &r.attn_v.0, &r.attn_v.1, pd, pd, &mut v_proj);

    let hd = 128.min(pd);
    let heads = (pd / hd).max(1);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut ctx = vec![0f32; nq * pd];
    for t in 0..nq {
        for h in 0..heads {
            let qh = &q_proj[t * pd + h * hd..][..hd];
            let mut sc = vec![0f32; n_pos];
            let mut mx = f32::NEG_INFINITY;
            for (j, s) in sc.iter_mut().enumerate() {
                *s = dot(qh, &k_proj[j * pd + h * hd..][..hd]) * scale;
                mx = mx.max(*s);
            }
            let mut sum = 0.0;
            for s in &mut sc {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let o = &mut ctx[t * pd + h * hd..][..hd];
            for (j, &s) in sc.iter().enumerate() {
                let w = s / sum;
                let vh = &v_proj[j * pd + h * hd..][..hd];
                for i in 0..hd {
                    o[i] += w * vh[i];
                }
            }
        }
    }
    let mut attn_out = vec![0f32; nq * pd];
    linear(&ctx, &r.attn_o.0, &r.attn_o.1, pd, pd, &mut attn_out);
    let mut normed = vec![0f32; nq * pd];
    layer_norm(&attn_out, &r.ln_post, pd, eps, &mut normed);
    let mut out = vec![0f32; nq * pd];
    linear(&normed, &r.proj, &vec![0.0; pd], pd, pd, &mut out);
    out
}

/// `(cos, sin)` for `Inkling2V` 2D RoPE (`build_rope_2d` with `pos_w` first half, `pos_h` second
/// half, `freq_base = 10000`, `interleave_freq = false`). Token 0 is CLS at `(0, 0)`; patches are
/// 1-indexed `(x + 1, y + 1)` in row-major order. Rotates adjacent pairs `(2i, 2i + 1)`.
pub fn rope_table_inkling2v(nx: usize, ny: usize, hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let sect = half / 2;
    let theta_scale = 10000f32.powf(-2.0 / half as f32);
    let mut out = Vec::with_capacity((nx * ny + 1) * half * 2);
    // Token 0: CLS at (0, 0)
    for _ in 0..half {
        out.push(1.0);
        out.push(0.0);
    }
    for y in 0..ny {
        for x in 0..nx {
            let (pw, ph) = (x + 1, y + 1);
            for i in 0..half {
                let (pos, k) = if i < sect { (pw, i) } else { (ph, i - sect) };
                let th = pos as f32 * theta_scale.powi(k as i32);
                out.push(th.cos());
                out.push(th.sin());
            }
        }
    }
    out
}

/// Bilinear interpolation with `align_corners = false` (`pixel_offset = 0.5`), matching
/// `ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR)`.
pub fn interpolated_positions_half_pixel(
    pos: &[f32],
    s: usize,
    e: usize,
    nx: usize,
    ny: usize,
) -> Vec<f32> {
    if nx == s && ny == s {
        return pos.to_vec();
    }
    let sfx = nx as f32 / s as f32;
    let sfy = ny as f32 / s as f32;
    let mut out = vec![0f32; nx * ny * e];
    for y in 0..ny {
        let fy = (y as f32 + 0.5) / sfy - 0.5;
        let y0_i = fy.floor() as isize;
        let y0 = y0_i.clamp(0, s as isize - 1) as usize;
        let y1 = (y0_i + 1).clamp(0, s as isize - 1) as usize;
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..nx {
            let fx = (x as f32 + 0.5) / sfx - 0.5;
            let x0_i = fx.floor() as isize;
            let x0 = x0_i.clamp(0, s as isize - 1) as usize;
            let x1 = (x0_i + 1).clamp(0, s as isize - 1) as usize;
            let dx = (fx - x0 as f32).clamp(0.0, 1.0);
            let g = |yy: usize, xx: usize| &pos[(yy * s + xx) * e..][..e];
            let (a, b, c, d) = (g(y0, x0), g(y0, x1), g(y1, x0), g(y1, x1));
            for (i, o) in out[(y * nx + x) * e..][..e].iter_mut().enumerate() {
                *o = a[i] * (1.0 - dx) * (1.0 - dy)
                    + b[i] * dx * (1.0 - dy)
                    + c[i] * (1.0 - dx) * dy
                    + d[i] * dx * dy;
            }
        }
    }
    out
}

/// The learned `s × s` grid (`e` values each) resampled to `nx × ny` (bilinear, align-corners),
/// row `y · nx + x`.
pub fn interpolated_positions(pos: &[f32], s: usize, e: usize, nx: usize, ny: usize) -> Vec<f32> {
    if nx == s && ny == s {
        return pos.to_vec();
    }
    let scale = |n_out: usize| {
        if n_out > 1 {
            (s - 1) as f32 / (n_out - 1) as f32
        } else {
            0.0
        }
    };
    let (sx, sy) = (scale(nx), scale(ny));
    let mut out = vec![0f32; nx * ny * e];
    for y in 0..ny {
        let fy = y as f32 * sy;
        let y0 = (fy.floor() as usize).min(s - 1);
        let y1 = (y0 + 1).min(s - 1);
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..nx {
            let fx = x as f32 * sx;
            let x0 = (fx.floor() as usize).min(s - 1);
            let x1 = (x0 + 1).min(s - 1);
            let dx = (fx - x0 as f32).clamp(0.0, 1.0);
            let g = |yy: usize, xx: usize| &pos[(yy * s + xx) * e..][..e];
            let (a, b, c, d) = (g(y0, x0), g(y0, x1), g(y1, x0), g(y1, x1));
            for (i, o) in out[(y * nx + x) * e..][..e].iter_mut().enumerate() {
                *o = a[i] * (1.0 - dx) * (1.0 - dy)
                    + b[i] * dx * (1.0 - dy)
                    + c[i] * (1.0 - dx) * dy
                    + d[i] * dx * dy;
            }
        }
    }
    out
}

/// What the GPU tower takes (see `rustico_cuda::VitInput` / `rustico_sycl::VitInput`): patches,
/// position embeddings and rotary tables in token order.
pub struct TowerInput {
    pub n: usize,
    pub nx: usize,
    pub ny: usize,
    pub patches: Vec<f32>,
    pub pos: Vec<f32>,
    pub cls: Option<Vec<f32>>,
    pub rope: Vec<f32>,
}

/// The host part of the GPU encoder: only the learned position grid (and optional CLS token) is
/// loaded here (~4–10 MB); the matrices are streamed to the device from the file.
pub struct InputPrep {
    cfg: VisionConfig,
    pos: Vec<f32>,
    cls: Option<Vec<f32>>,
}

impl InputPrep {
    pub fn load(f: &GgufFile, cfg: &VisionConfig) -> Result<Self, EncoderError> {
        let e = cfg.n_embd;
        let want = e * cfg.n_pos_side * cfg.n_pos_side;
        let cls = if cfg.projector == Projector::Inkling2V {
            let mut c = load(f, "v.class_embd", e)?;
            let cp = load(f, "v.class_position_embd.weight", e)?;
            for (a, b) in c.iter_mut().zip(&cp) {
                *a += b;
            }
            Some(c)
        } else {
            None
        };
        let pos = if cfg.projector == Projector::Pixtral {
            Vec::new()
        } else {
            load(f, "v.position_embd.weight", want)?
        };
        Ok(Self {
            cfg: cfg.clone(),
            pos,
            cls,
        })
    }

    pub fn prepare(&self, img: &PreprocessedImage) -> Result<TowerInput, EncoderError> {
        let c = &self.cfg;
        let (p, e, m) = (c.patch_size, c.n_embd, c.merge);
        if img.w % c.align() != 0 || img.h % c.align() != 0 || img.w == 0 || img.h == 0 {
            return Err(EncoderError::Size {
                w: img.w,
                h: img.h,
                align: c.align(),
            });
        }
        let (nx, ny) = (img.w / p, img.h / p);
        let is_ink = c.projector == Projector::Inkling2V;
        let is_pixtral = c.projector == Projector::Pixtral;
        let coords: Vec<(usize, usize)> = if is_ink || is_pixtral {
            (0..ny)
                .flat_map(|py| (0..nx).map(move |px| (py, px)))
                .collect()
        } else {
            token_coords(nx, ny, m)
        };
        let plane = img.w * img.h;
        let mut patches = vec![0f32; coords.len() * 3 * p * p];
        for (t, &(py, px)) in coords.iter().enumerate() {
            let patch = &mut patches[t * 3 * p * p..][..3 * p * p];
            for ch in 0..3 {
                for ky in 0..p {
                    let src = &img.data[ch * plane + (py * p + ky) * img.w + px * p..][..p];
                    patch[(ch * p + ky) * p..][..p].copy_from_slice(src);
                }
            }
        }
        // Position rows in token order (Pixtral uses 2D RoPE only, no absolute pos embeddings).
        let pos = if is_pixtral {
            Vec::new()
        } else {
            let grid = if is_ink {
                interpolated_positions_half_pixel(&self.pos, c.n_pos_side, e, nx, ny)
            } else {
                interpolated_positions(&self.pos, c.n_pos_side, e, nx, ny)
            };
            let mut pos = vec![0f32; coords.len() * e];
            for (t, &(py, px)) in coords.iter().enumerate() {
                pos[t * e..][..e].copy_from_slice(&grid[(py * nx + px) * e..][..e]);
            }
            pos
        };
        let rope = if is_ink {
            rope_table_inkling2v(nx, ny, c.head_dim())
        } else if is_pixtral {
            rope_table_pixtral(nx, ny, c.head_dim())
        } else {
            rope_table(&coords, c.head_dim())
        };
        Ok(TowerInput {
            n: coords.len(),
            nx,
            ny,
            patches,
            pos,
            cls: self.cls.clone(),
            rope,
        })
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight partial sums so the loop vectorizes.
    let mut acc = [0f32; 8];
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    let tail: f32 = a
        .chunks_exact(8)
        .remainder()
        .iter()
        .zip(b.chunks_exact(8).remainder())
        .map(|(x, y)| x * y)
        .sum();
    acc.iter().sum::<f32>() + tail
}

/// `f(token_index, row)` for every `row_len` row of `out`, on all cores.
fn par_chunks(out: &mut [f32], row_len: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = out.len() / row_len;
    let th = std::thread::available_parallelism()
        .map_or(1, |v| v.get())
        .min(n.max(1));
    let per = n.div_ceil(th).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, row) in chunk.chunks_mut(row_len).enumerate() {
                    f(ci * per + i, row);
                }
            });
        }
    });
}

/// `out[t] = W · x[t] + b`, `W` is `n_out × n_in` (row per output).
fn linear(x: &[f32], w: &[f32], b: &[f32], n_in: usize, n_out: usize, out: &mut [f32]) {
    par_chunks(out, n_out, |t, row| {
        let xt = &x[t * n_in..][..n_in];
        for (o, r) in row.iter_mut().enumerate() {
            *r = dot(&w[o * n_in..][..n_in], xt) + b[o];
        }
    });
}

fn rms_norm_rows(x: &[f32], w: &[f32], e: usize, eps: f32, out: &mut [f32]) {
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        let ss: f32 = xr.iter().map(|v| v * v).sum::<f32>() / e as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        for i in 0..e {
            or[i] = xr[i] * inv * w[i];
        }
    }
}

fn layer_norm(x: &[f32], wb: &(Vec<f32>, Vec<f32>), e: usize, eps: f32, out: &mut [f32]) {
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        let mean = xr.iter().sum::<f32>() / e as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / e as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..e {
            or[i] = (xr[i] - mean) * inv * wb.0[i] + wb.1[i];
        }
    }
}

/// Exact erf-based GELU (`FFN_GELU_ERF` in llama.cpp): `0.5 * x * (1 + erf(x / sqrt(2)))`.
/// Uses Abramowitz & Stegun 7.1.26 (max error < 1.5e-7).
fn gelu_erf(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly =
        ((((1.0614054 * t - 1.453152) * t + 1.4214137) * t - 0.28449674) * t + 0.2548296) * t;
    let erf = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf)
}

/// ggml's `gelu` (tanh approximation); llama.cpp's CPU path looks it up in an f16 table.
fn gelu(x: f32) -> f32 {
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        const C: f32 = 0.797_884_6; // sqrt(2/π)
        0.5 * x * (1.0 + (C * x * (1.0 + 0.044715 * x * x)).tanh())
    }
}

/// Full or window-masked multi-head attention over `qkv` rows `[q | k | v]`.
fn attention_windowed(
    qkv: &[f32],
    n: usize,
    heads: usize,
    hd: usize,
    win_id: Option<&[usize]>,
) -> Vec<f32> {
    let e = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; n * e];
    par_chunks(&mut out, e, |t, row| {
        let mut sc = vec![0f32; n];
        let my_win = win_id.map(|w| w[t]);
        for h in 0..heads {
            let q = &qkv[t * 3 * e + h * hd..][..hd];
            let mut max = f32::NEG_INFINITY;
            for (j, s) in sc.iter_mut().enumerate() {
                if let (Some(mw), Some(ws)) = (my_win, win_id)
                    && ws[j] != mw
                {
                    *s = f32::NEG_INFINITY;
                    continue;
                }
                *s = dot(q, &qkv[j * 3 * e + e + h * hd..][..hd]) * scale;
                max = max.max(*s);
            }
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                if s.is_finite() {
                    *s = (*s - max).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            let o = &mut row[h * hd..][..hd];
            for (j, &s) in sc.iter().enumerate() {
                if s == 0.0 {
                    continue;
                }
                let v = &qkv[j * 3 * e + 2 * e + h * hd..][..hd];
                let w = s / sum;
                for i in 0..hd {
                    o[i] += w * v[i];
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2v_rope_and_pos_interp_shapes() {
        let rope = rope_table_inkling2v(4, 2, 64);
        // 1 CLS + 8 patches = 9 tokens, 32 pairs × (cos, sin)
        assert_eq!(rope.len(), 9 * 32 * 2);
        // CLS token at (0, 0) has cos=1, sin=0 everywhere.
        for i in 0..32 {
            assert!((rope[2 * i] - 1.0).abs() < 1e-6);
            assert!(rope[2 * i + 1].abs() < 1e-6);
        }
        // Half-pixel bilinear interpolation preserves constant grids.
        let flat = vec![3.5f32; 4 * 4 * 8];
        let res = interpolated_positions_half_pixel(&flat, 4, 8, 6, 2);
        assert_eq!(res.len(), 6 * 2 * 8);
        assert!(res.iter().all(|&v| (v - 3.5).abs() < 1e-6));
    }

    /// Golden values from `llama-mtmd-debug -p encode` (llama.cpp, mmproj-BF16, f32 CPU):
    /// first and last values of some output rows. llama.cpp's GELU is an f16 table and its
    /// attention f16, so the tolerance is 4e-3.
    /// Needs the file: `RUSTICO_MMPROJ=… cargo test --release -p rustico-vision -- --ignored`.
    #[test]
    #[ignore]
    fn matches_llama_cpp_on_synthetic_images() {
        let f = GgufFile::open(std::env::var("RUSTICO_MMPROJ").expect("RUSTICO_MMPROJ")).unwrap();
        let cfg = VisionConfig::from_header(&f.header).unwrap();
        let enc = VisionEncoder::load(&f, &cfg).unwrap();
        let d = cfg.proj_dim;
        let check = |kind: &str, n: usize, tokens: usize, rows: &[(usize, [f32; 6])]| {
            let out = enc.encode(&crate::synthetic(kind, n)).unwrap();
            assert_eq!(out.len(), tokens * d, "{kind}");
            for (r, want) in rows {
                let row = &out[r * d..(r + 1) * d];
                let got = [row[0], row[1], row[2], row[d - 3], row[d - 2], row[d - 1]];
                for (g, w) in got.iter().zip(want) {
                    assert!((g - w).abs() < 4e-3, "{kind} row {r}: {got:?} vs {want:?}");
                }
            }
        };
        check(
            "gray",
            128,
            16,
            &[
                (0, [-0.0431, 0.0793, 0.1404, -0.0132, 0.0843, 0.0009]),
                (1, [0.0092, 0.0963, 0.0118, -0.0188, 0.0287, 0.0229]),
                (15, [0.0476, 0.0377, 0.0275, -0.0668, 0.0395, 0.0247]),
            ],
        );
        check(
            "rainbow",
            160,
            25,
            &[
                (0, [0.0758, 0.0387, 0.2513, 0.1765, 0.1757, -0.1220]),
                (1, [-0.0295, 0.0702, 0.0549, -0.0240, 0.0650, -0.0159]),
                (24, [0.0229, -0.0026, 0.0353, -0.0443, 0.0273, 0.0013]),
            ],
        );
    }
}

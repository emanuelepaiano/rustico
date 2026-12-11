//! Reference CPU encoder (f32): the Qwen3-VL vision tower and merger, after
//! `tools/mtmd/models/qwen3vl.cpp` (llama.cpp, MIT). Slow and simple on purpose: it is the
//! correctness reference for the GPU encoder.

use rustico_gguf::{GgmlType, GgufFile};

use crate::{PreprocessedImage, VisionConfig};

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
    up: (Vec<f32>, Vec<f32>),
    down: (Vec<f32>, Vec<f32>),
}

/// All weights as f32 (the file has BF16 matrices): about 1.8 GB for the Qwen4 tower.
pub struct VisionEncoder {
    cfg: VisionConfig,
    /// `patch_embd.weight + patch_embd.weight.1` (a still image is both temporal frames).
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    post_ln: (Vec<f32>, Vec<f32>),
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

impl VisionEncoder {
    pub fn load(f: &GgufFile, cfg: &VisionConfig) -> Result<Self, EncoderError> {
        let (e, ff) = (cfg.n_embd, cfg.n_ff);
        let p = cfg.patch_size;
        let pn = 3 * p * p * e;
        let mut patch_w = load(f, "v.patch_embd.weight", pn)?;
        for (a, b) in patch_w
            .iter_mut()
            .zip(load(f, "v.patch_embd.weight.1", pn)?)
        {
            *a += b;
        }
        let pair = |w: &str, b: &str, n_in: usize, n_out: usize| -> Result<_, EncoderError> {
            Ok((load(f, w, n_in * n_out)?, load(f, b, n_out)?))
        };
        let norm =
            |w: &str, b: &str| -> Result<_, EncoderError> { Ok((load(f, w, e)?, load(f, b, e)?)) };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let n = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(Block {
                ln1: norm(&n("ln1.weight"), &n("ln1.bias"))?,
                ln2: norm(&n("ln2.weight"), &n("ln2.bias"))?,
                qkv: pair(&n("attn_qkv.weight"), &n("attn_qkv.bias"), e, 3 * e)?,
                out: pair(&n("attn_out.weight"), &n("attn_out.bias"), e, e)?,
                up: pair(&n("ffn_up.weight"), &n("ffn_up.bias"), e, ff)?,
                down: pair(&n("ffn_down.weight"), &n("ffn_down.bias"), ff, e)?,
            });
        }
        let m = cfg.merge * cfg.merge * e;
        Ok(Self {
            cfg: cfg.clone(),
            patch_w,
            patch_b: load(f, "v.patch_embd.bias", e)?,
            pos: load(
                f,
                "v.position_embd.weight",
                e * cfg.n_pos_side * cfg.n_pos_side,
            )?,
            blocks,
            post_ln: norm("v.post_ln.weight", "v.post_ln.bias")?,
            mm0: pair("mm.0.weight", "mm.0.bias", m, m)?,
            mm2: pair("mm.2.weight", "mm.2.bias", m, cfg.proj_dim)?,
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
        let n = nx * ny;

        let coords = token_coords(nx, ny, m);

        // Patch embedding (conv 16×16 stride 16) + bias + interpolated position embedding.
        let pos = interpolated_positions(&self.pos, c.n_pos_side, e, nx, ny);
        let mut x = vec![0f32; n * e];
        let plane = img.w * img.h;
        par_chunks(&mut x, e, |t, row| {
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
                *r = dot(w, &patch) + self.patch_b[o] + pos[(py * nx + px) * e + o];
            }
        });

        let hd = c.head_dim();
        let half = hd / 2; // rotated pairs per head: (i, i + half)
        let rope = rope_table(&coords, hd);

        trace("inp_pos_emb", &x);
        let mut cur = vec![0f32; n * e];
        for (li, b) in self.blocks.iter().enumerate() {
            // Attention.
            layer_norm(&x, &b.ln1, e, c.eps, &mut cur);
            let mut qkv = vec![0f32; n * 3 * e];
            linear(&cur, &b.qkv.0, &b.qkv.1, e, 3 * e, &mut qkv);
            for t in 0..n {
                for part in 0..2 {
                    for h in 0..c.n_head {
                        let v = &mut qkv[t * 3 * e + part * e + h * hd..][..hd];
                        for i in 0..half {
                            let (cs, sn) = (rope[(t * half + i) * 2], rope[(t * half + i) * 2 + 1]);
                            let (a, bb) = (v[i], v[i + half]);
                            v[i] = a * cs - bb * sn;
                            v[i + half] = a * sn + bb * cs;
                        }
                    }
                }
            }
            let ctx = attention(&qkv, n, c.n_head, hd);
            let mut proj = vec![0f32; n * e];
            linear(&ctx, &b.out.0, &b.out.1, e, e, &mut proj);
            for (a, b) in x.iter_mut().zip(&proj) {
                *a += b;
            }
            // Feed-forward.
            layer_norm(&x, &b.ln2, e, c.eps, &mut cur);
            let mut h = vec![0f32; n * c.n_ff];
            linear(&cur, &b.up.0, &b.up.1, e, c.n_ff, &mut h);
            h.iter_mut().for_each(|v| *v = gelu(*v));
            linear(&h, &b.down.0, &b.down.1, c.n_ff, e, &mut proj);
            for (a, b) in x.iter_mut().zip(&proj) {
                *a += b;
            }
            trace(&format!("layer_out-{li}"), &x);
        }

        layer_norm(&x, &self.post_ln, e, c.eps, &mut cur);
        // Merge 2×2 neighbours: consecutive tokens, concatenated.
        let me = m * m * e;
        let nt = n / (m * m);
        let mut h = vec![0f32; nt * me];
        linear(&cur, &self.mm0.0, &self.mm0.1, me, me, &mut h);
        h.iter_mut().for_each(|v| *v = gelu(*v));
        let mut out = vec![0f32; nt * c.proj_dim];
        linear(&h, &self.mm2.0, &self.mm2.1, me, c.proj_dim, &mut out);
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

/// What the GPU tower takes (see `rustico_cuda::VitInput`): patches, position embeddings and
/// rotary tables in token order.
pub struct TowerInput {
    pub n: usize,
    pub patches: Vec<f32>,
    pub pos: Vec<f32>,
    pub rope: Vec<f32>,
}

/// The host part of the GPU encoder: only the learned position grid is loaded here (10 MB); the
/// matrices are streamed to the device from the file.
pub struct InputPrep {
    cfg: VisionConfig,
    pos: Vec<f32>,
}

impl InputPrep {
    pub fn load(f: &GgufFile, cfg: &VisionConfig) -> Result<Self, EncoderError> {
        let want = cfg.n_embd * cfg.n_pos_side * cfg.n_pos_side;
        Ok(Self {
            cfg: cfg.clone(),
            pos: load(f, "v.position_embd.weight", want)?,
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
        let coords = token_coords(nx, ny, m);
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
        // Position rows in token order.
        let grid = interpolated_positions(&self.pos, c.n_pos_side, e, nx, ny);
        let mut pos = vec![0f32; coords.len() * e];
        for (t, &(py, px)) in coords.iter().enumerate() {
            pos[t * e..][..e].copy_from_slice(&grid[(py * nx + px) * e..][..e]);
        }
        Ok(TowerInput {
            n: coords.len(),
            patches,
            pos,
            rope: rope_table(&coords, c.head_dim()),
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

/// Full (unmasked) multi-head attention over `qkv` rows `[q | k | v]`.
fn attention(qkv: &[f32], n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let e = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; n * e];
    par_chunks(&mut out, e, |t, row| {
        let mut sc = vec![0f32; n];
        for h in 0..heads {
            let q = &qkv[t * 3 * e + h * hd..][..hd];
            let mut max = f32::NEG_INFINITY;
            for (j, s) in sc.iter_mut().enumerate() {
                *s = dot(q, &qkv[j * 3 * e + e + h * hd..][..hd]) * scale;
                max = max.max(*s);
            }
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let o = &mut row[h * hd..][..hd];
            for (j, s) in sc.iter().enumerate() {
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

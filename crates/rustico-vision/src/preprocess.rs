use crate::{Projector, VisionConfig};

#[derive(Debug, thiserror::Error)]
pub enum PreprocessError {
    #[error("cannot decode the image: {0}")]
    Decode(String),
    #[error("empty image")]
    Empty,
    #[error("image of {w}×{h} pixels is too large")]
    TooLarge { w: usize, h: usize },
}

/// 8-bit RGB, row-major, interleaved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// Decode PNG or JPEG bytes (alpha is dropped, as the reference does for RGB inputs).
pub fn decode(bytes: &[u8]) -> Result<Rgb8, PreprocessError> {
    let img = image::load_from_memory(bytes).map_err(|e| PreprocessError::Decode(e.to_string()))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    if w == 0 || h == 0 {
        return Err(PreprocessError::Empty);
    }
    Ok(Rgb8 {
        w,
        h,
        data: rgb.into_raw(),
    })
}

/// Normalized pixels, planar `CHW`, and the patch grid they make.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl PreprocessedImage {
    /// Tokens the LLM sees after the 2×2 merge.
    pub fn n_tokens(&self, cfg: &VisionConfig) -> usize {
        (self.w / cfg.align()) * (self.h / cfg.align())
    }
}

pub struct Preprocessor<'a> {
    cfg: &'a VisionConfig,
}

impl<'a> Preprocessor<'a> {
    pub fn new(cfg: &'a VisionConfig) -> Self {
        Self { cfg }
    }

    /// `calc_size_preserved_ratio` of mtmd with round-half-even (Python `round`), in the f32
    /// arithmetic of the C++ code.
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let f = self.cfg.align();
        let round = |x: usize| ((x as f32 / f as f32).round_ties_even() as usize) * f;
        let ceil = |x: f32| ((x / f as f32).ceil() as usize) * f;
        let floor = |x: f32| ((x / f as f32).floor() as usize) * f;
        let mut wb = f.max(round(w));
        let mut hb = f.max(round(h));
        let (min_p, max_p) = (self.cfg.min_pixels, self.cfg.max_pixels);
        if hb * wb > max_p {
            let beta = ((h as f32) * (w as f32) / max_p as f32).sqrt();
            hb = f.max(floor(h as f32 / beta));
            wb = f.max(floor(w as f32 / beta));
        } else if hb * wb < min_p {
            let beta = (min_p as f32 / ((h as f32) * (w as f32))).sqrt();
            hb = ceil(h as f32 * beta);
            wb = ceil(w as f32 * beta);
        }
        (wb, hb)
    }

    pub fn run(&self, img: &Rgb8) -> Result<PreprocessedImage, PreprocessError> {
        if img.w == 0 || img.h == 0 {
            return Err(PreprocessError::Empty);
        }
        if img.w > 65536 || img.h > 65536 {
            return Err(PreprocessError::TooLarge { w: img.w, h: img.h });
        }
        if self.cfg.projector == Projector::Inkling2V {
            return self.run_inkling2v(img);
        }
        let (tw, th) = self.target_size(img.w, img.h);
        let r = resize_bicubic(img, tw, th);
        let n = tw * th;
        let mut data = vec![0f32; 3 * n];
        for (i, px) in r.data.chunks_exact(3).enumerate() {
            for c in 0..3 {
                data[c * n + i] = (px[c] as f32 / 255.0 - self.cfg.mean[c]) / self.cfg.std[c];
            }
        }
        Ok(PreprocessedImage { w: tw, h: th, data })
    }

    /// `mtmd_image_preprocessor_inkling2v::preprocess`: only resize when aligned area exceeds
    /// `max_pixels`, then pad right/bottom to a multiple of `align` with `-1.0` in raw pixel
    /// space before `(px - mean*255) / (std*255)` normalization.
    fn run_inkling2v(&self, img: &Rgb8) -> Result<PreprocessedImage, PreprocessError> {
        let align = self.cfg.align();
        let align_up = |x: usize| x.div_ceil(align) * align;
        let too_large = self.cfg.max_pixels > 0
            && (align_up(img.w) as u64) * (align_up(img.h) as u64) > self.cfg.max_pixels as u64;
        let resized;
        let src = if too_large {
            let (rw, rh) = self.target_size(img.w, img.h);
            resized = resize_bicubic(img, rw, rh);
            &resized
        } else {
            img
        };
        let tw = align_up(src.w);
        let th = align_up(src.h);
        let n = tw * th;
        let mut data = vec![0f32; 3 * n];
        let pad_val: [f32; 3] =
            std::array::from_fn(|c| (-1.0 / 255.0 - self.cfg.mean[c]) / self.cfg.std[c]);
        for c in 0..3 {
            data[c * n..(c + 1) * n].fill(pad_val[c]);
        }
        for y in 0..src.h {
            for x in 0..src.w {
                let s_idx = (y * src.w + x) * 3;
                let d_idx = y * tw + x;
                for c in 0..3 {
                    data[c * n + d_idx] =
                        (src.data[s_idx + c] as f32 / 255.0 - self.cfg.mean[c]) / self.cfg.std[c];
                }
            }
        }
        Ok(PreprocessedImage { w: tw, h: th, data })
    }
}

const PRECISION_BITS: u32 = 22;

/// Pillow's bicubic filter, `a = −0.5`.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Per output pixel: first input index, and fixed-point weights (`PRECISION_BITS` fractional).
fn weights(n_in: usize, n_out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    (0..n_out)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(n_in);
            let ws: Vec<f64> = (0..xmax - xmin)
                .map(|x| bicubic((x as f64 + xmin as f64 - center + 0.5) / filterscale))
                .collect();
            let sum: f64 = ws.iter().sum();
            let fx = (1u64 << PRECISION_BITS) as f64;
            let q = ws
                .iter()
                .map(|&w| {
                    let w = if sum != 0.0 { w / sum } else { w };
                    // Pillow adds ±0.5 then truncates toward zero.
                    (w * fx + if w < 0.0 { -0.5 } else { 0.5 }) as i32
                })
                .collect();
            (xmin, q)
        })
        .collect()
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Pillow-compatible separable bicubic resize (horizontal pass, then vertical), as mtmd's
/// `resize_pillow`; a dimension that does not change is left alone.
pub fn resize_bicubic(img: &Rgb8, tw: usize, th: usize) -> Rgb8 {
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut cur = img.clone();
    if tw != cur.w {
        let wt = weights(cur.w, tw);
        let mut out = vec![0u8; tw * cur.h * 3];
        for y in 0..cur.h {
            let row = &cur.data[y * cur.w * 3..(y + 1) * cur.w * 3];
            for (x, (xmin, k)) in wt.iter().enumerate() {
                let mut s = [half; 3];
                for (j, &w) in k.iter().enumerate() {
                    for c in 0..3 {
                        s[c] += row[(xmin + j) * 3 + c] as i32 * w;
                    }
                }
                for c in 0..3 {
                    out[(y * tw + x) * 3 + c] = clip8(s[c] >> PRECISION_BITS);
                }
            }
        }
        cur = Rgb8 {
            w: tw,
            h: cur.h,
            data: out,
        };
    }
    if th != cur.h {
        let wt = weights(cur.h, th);
        let re = cur.w * 3;
        let mut out = vec![0u8; re * th];
        let mut acc = vec![0i32; re];
        for (y, (ymin, k)) in wt.iter().enumerate() {
            acc.fill(half);
            for (j, &w) in k.iter().enumerate() {
                let row = &cur.data[(ymin + j) * re..(ymin + j + 1) * re];
                for (a, &p) in acc.iter_mut().zip(row) {
                    *a += p as i32 * w;
                }
            }
            for (o, &a) in out[y * re..(y + 1) * re].iter_mut().zip(&acc) {
                *o = clip8(a >> PRECISION_BITS);
            }
        }
        cur = Rgb8 {
            w: cur.w,
            h: th,
            data: out,
        };
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VisionConfig {
        VisionConfig {
            projector: Projector::Qwen3Vl,
            n_embd: 1152,
            n_ff: 4304,
            n_layer: 27,
            n_head: 16,
            patch_size: 16,
            n_pos_side: 48,
            merge: 2,
            proj_dim: 2048,
            eps: 1e-6,
            mean: [0.5; 3],
            std: [0.5; 3],
            min_pixels: 8 * 1024,
            max_pixels: 2116 * 1024,
            n_wa_pattern: 0,
        }
    }

    #[test]
    fn target_size_rounds_to_multiples_and_respects_limits() {
        let c = cfg();
        let p = Preprocessor::new(&c);
        assert_eq!(p.target_size(640, 480), (640, 480));
        assert_eq!(p.target_size(650, 470), (640, 480));
        // Tiny: scaled up to at least 8 tokens (8192 px).
        let (w, h) = p.target_size(32, 32);
        assert!(w * h >= 8192 && w % 32 == 0 && h % 32 == 0, "{w}×{h}");
        // Huge: scaled down under 2116 tokens.
        let (w, h) = p.target_size(4000, 3000);
        assert!(
            w * h <= 2116 * 1024 && w % 32 == 0 && h % 32 == 0,
            "{w}×{h}"
        );
        // Half-even: 144 / 32 = 4.5 → 4, 176 / 32 = 5.5 → 6.
        assert_eq!(p.target_size(144, 500).0, 128);
        assert_eq!(p.target_size(176, 500).0, 192);
    }

    #[test]
    fn flat_image_stays_flat_and_normalizes() {
        let c = cfg();
        let img = Rgb8 {
            w: 100,
            h: 70,
            data: vec![128; 100 * 70 * 3],
        };
        let out = Preprocessor::new(&c).run(&img).unwrap();
        assert_eq!((out.w % 32, out.h % 32), (0, 0));
        let want = (128.0 / 255.0 - 0.5) / 0.5;
        assert!(out.data.iter().all(|&v| (v - want).abs() < 1e-6));
        assert_eq!(out.data.len(), 3 * out.w * out.h);
        assert_eq!(out.n_tokens(&c), (out.w / 32) * (out.h / 32));
    }

    #[test]
    fn same_size_is_untouched_and_weights_sum_to_one() {
        let img = Rgb8 {
            w: 64,
            h: 64,
            data: (0..64 * 64 * 3).map(|i| (i % 251) as u8).collect(),
        };
        assert_eq!(resize_bicubic(&img, 64, 64), img);
        for (n_in, n_out) in [(100, 64), (64, 100), (1000, 32)] {
            for (_, k) in weights(n_in, n_out) {
                let s: i64 = k.iter().map(|&w| w as i64).sum();
                assert!((s - (1 << PRECISION_BITS)).abs() < 8, "{n_in}→{n_out}: {s}");
            }
        }
    }

    #[test]
    fn png_roundtrip_decodes() {
        let mut buf = Vec::new();
        let img =
            image::RgbImage::from_fn(5, 3, |x, y| image::Rgb([x as u8 * 40, y as u8 * 80, 7]));
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        let d = decode(&buf).unwrap();
        assert_eq!((d.w, d.h), (5, 3));
        assert_eq!(&d.data[0..3], &[0, 0, 7]);
        assert!(decode(b"not an image").is_err());
    }

    #[test]
    fn inkling2v_pads_without_resizing_small_images() {
        let c = VisionConfig {
            projector: Projector::Inkling2V,
            n_embd: 1024,
            n_ff: 4096,
            n_layer: 23,
            n_head: 16,
            patch_size: 20,
            n_pos_side: 32,
            merge: 2,
            proj_dim: 2304,
            eps: 1e-5,
            mean: [0.5; 3],
            std: [0.5; 3],
            min_pixels: 40 * 40,
            max_pixels: 32 * 32 * 40 * 40,
            n_wa_pattern: 0,
        };
        let img = Rgb8 {
            w: 50,
            h: 30,
            data: vec![255; 50 * 30 * 3],
        };
        let out = Preprocessor::new(&c).run(&img).unwrap();
        // Aligned up to 80×40 without resizing.
        assert_eq!((out.w, out.h), (80, 40));
        assert_eq!(out.n_tokens(&c), 2);
        // Real pixel (0, 0) = (255/255 - 0.5)/0.5 = 1.0
        assert!((out.data[0] - 1.0).abs() < 1e-6);
        // Padded pixel (50, 0) = (-1/255 - 0.5)/0.5
        let want_pad = (-1.0 / 255.0 - 0.5) / 0.5;
        assert!((out.data[50] - want_pad).abs() < 1e-6);
    }
}

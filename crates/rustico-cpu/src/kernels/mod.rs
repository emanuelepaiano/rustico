//! Quantized matrix–vector kernels on the GGUF blocks of the routed experts (M4).
//!
//! The activations are quantized to Q8_K (blocks of 256 `i8` with an f32 scale and the sums of
//! each 16 values), then every weight row is dotted with them in integers, block by block, as
//! llama.cpp does (`ggml_vec_dot_*_q8_K`). Ports of `ggml/src/ggml-cpu/quants.c` and
//! `arch/x86/quants.c` (llama.cpp, MIT, commit 5c28615b8).
//!
//! - [`scalar`]: the reference, one function per type, the integer sums of the C code.
//! - [`avx2`]: the same integer sums with AVX2, so its results are **bit-identical** to the
//!   scalar ones (same float operations in the same order); chosen at run time.
//! - [`avx512`]: two sub-blocks per vector, VNNI and mask-register signs; also bit-identical;
//!   preferred when the CPU has AVX-512 F/BW/VL/VNNI.

mod avx2;
mod avx512;
pub mod experts;
pub mod float;
#[cfg(target_arch = "x86_64")]
mod kquants;
pub mod mxfp4;
pub mod q8;
pub mod scalar;

use rustico_gguf::GgmlType;
use rustico_quant::QK_K;

/// 256 activations quantized to `i8` (`x ≈ d · qs`), with the sums of each 16 `qs`.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct BlockQ8K {
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
    pub d: f32,
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
            d: 0.0,
        }
    }
}

float::per_isa! {
    /// `quantize_row_q8_K_ref`: scale `−127 / max` with the sign of the largest value, nearest
    /// integer with ties to even, clamped to 127. `x.len()` must be `out.len() · 256`.
    pub fn quantize_q8k(x: &[f32], out: &mut [BlockQ8K]) {
        assert_eq!(x.len(), out.len() * QK_K, "Q8_K: {} values", x.len());
        for (b, y) in x.chunks_exact(QK_K).zip(out.iter_mut()) {
            let mut m = [0f32; 16];
            for c in b.chunks_exact(16) {
                for i in 0..16 {
                    let v = c[i].abs();
                    m[i] = if v > m[i] { v } else { m[i] };
                }
            }
            let amax = m.iter().fold(0f32, |m, &v| m.max(v));
            if amax == 0.0 {
                *y = BlockQ8K::default();
                continue;
            }
            // the first of the largest, with its sign
            let max = b.iter().copied().find(|v| v.abs() == amax).unwrap_or(amax);
            let iscale = -127.0 / max;
            for (q, &v) in y.qs.iter_mut().zip(b) {
                *q = ((iscale * v).round_ties_even() as i32).min(127) as i8;
            }
            for (s, q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)) {
                *s = q.iter().map(|&v| v as i16).sum();
            }
            y.d = 1.0 / iscale;
        }
    }
}

/// Dot product of one weight row (GGUF blocks) with Q8_K activations.
pub type DotFn = fn(row: &[u8], y: &[BlockQ8K]) -> f32;

/// Multi-token dot product of one weight row with `ys.len()` Q8_K activation vectors, writing
/// `out[t] = row · ys[t]` (decodes quantized weights once per row, bit-identical to `DotFn`).
pub type DotMultiFn = fn(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]);

/// Types with a Q8_K dot product.
pub fn supported(ty: GgmlType) -> bool {
    scalar::dot_fn(ty).is_some()
}

/// The fastest dot product of `ty` on this CPU (AVX-512, else AVX2, else the scalar reference).
pub fn dot_fn(ty: GgmlType) -> Option<DotFn> {
    if let Some(f) = avx512::dot_fn(ty) {
        return Some(f);
    }
    if avx2::available()
        && let Some(f) = avx2::dot_fn(ty)
    {
        return Some(f);
    }
    scalar::dot_fn(ty)
}

/// The fastest decode-once multi-token dot product of `ty` on this CPU, if available.
pub fn dot_multi_fn(ty: GgmlType) -> Option<DotMultiFn> {
    avx512::dot_multi_fn(ty)
}

/// Which implementation [`dot_fn`] picks for `ty`.
pub fn implementation(ty: GgmlType) -> &'static str {
    if avx512::dot_fn(ty).is_some() {
        return "avx512";
    }
    match (avx2::available(), avx2::dot_fn(ty).is_some(), supported(ty)) {
        (true, true, _) => "avx2",
        (_, _, true) => "scalar",
        _ => "none",
    }
}

/// `out[i] = W[r0 + i] · x` for the rows of `w` (`row_bytes` each), with `x` quantized as `y`.
pub fn matvec_rows(
    f: DotFn,
    w: &[u8],
    row_bytes: usize,
    r0: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    let rows = &w[r0 * row_bytes..(r0 + out.len()) * row_bytes];
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(row_bytes)) {
        *o = f(row, y);
    }
}

#[cfg(test)]
mod tests;

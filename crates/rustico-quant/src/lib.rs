//! ggml quantized block formats (Q4_K, Q6_K, IQ4_XS, ...) and reference dequantization.
//!
//! Scalar f32 reference, ported from `dequantize_row_*` in `ggml/src/ggml-quants.c` (llama.cpp,
//! MIT, commit 5c28615b8). Blocks are read exactly as stored in GGUF (little-endian, no
//! repacking). Arithmetic follows the C code's operation order so results match ggml up to
//! floating-point contraction (FMA) differences. Optimized kernels live in `rustico-cpu` /
//! `rustico-cuda` and are tested against this module.

// Index loops mirror the C code line by line, which keeps the port auditable against ggml.
#![allow(clippy::needless_range_loop)]

pub mod encode;
pub mod iq_buffer;
pub mod tables;

use rustico_gguf::GgmlType;
use tables::*;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum QuantError {
    #[error("dequantization of {0} is not supported")]
    Unsupported(GgmlType),
    #[error("{ty}: {src} source bytes do not match {dst} output values")]
    SizeMismatch {
        ty: GgmlType,
        src: usize,
        dst: usize,
    },
}

/// Super-block size of the K and IQ formats.
pub const QK_K: usize = 256;
/// Offset added to iq1 grid values (`IQ1S_DELTA` / `IQ1M_DELTA`).
const IQ1_DELTA: f32 = 0.125;

/// IEEE half → f32 (exact, including subnormals, inf and NaN).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalize.
            let shift = man.leading_zeros() - 21; // bring the top set bit to position 10
            let man = (man << shift) & 0x3ff;
            let exp = 127 - 15 + 1 - shift;
            sign | (exp << 23) | (man << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// bfloat16 → f32 (exact).
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn le16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

#[inline]
fn le32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

#[inline]
fn half(b: &[u8], i: usize) -> f32 {
    f16_to_f32(le16(b, i))
}

#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Dequantize `src` (whole blocks of type `ty`) into `dst`.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let bs = ty.block_size() as usize;
    let ts = ty.type_size() as usize;
    if src.len() % ts != 0 || src.len() / ts * bs != dst.len() {
        return Err(QuantError::SizeMismatch {
            ty,
            src: src.len(),
            dst: dst.len(),
        });
    }
    let f: fn(&[u8], &mut [f32]) = match ty {
        GgmlType::F32 => |b, y| {
            for (y, c) in y.iter_mut().zip(b.chunks_exact(4)) {
                *y = f32::from_le_bytes(c.try_into().unwrap());
            }
        },
        GgmlType::F16 => |b, y| y[0] = half(b, 0),
        GgmlType::BF16 => |b, y| y[0] = bf16_to_f32(le16(b, 0)),
        GgmlType::Q4_0 => block_q4_0,
        GgmlType::Q8_0 => block_q8_0,
        GgmlType::Q4_K => block_q4_k,
        GgmlType::Q5_K => block_q5_k,
        GgmlType::Q6_K => block_q6_k,
        GgmlType::Q8_K => block_q8_k,
        GgmlType::IQ2_XXS => block_iq2_xxs,
        GgmlType::IQ2_XS => block_iq2_xs,
        GgmlType::IQ2_S => block_iq2_s,
        GgmlType::IQ3_XXS => block_iq3_xxs,
        GgmlType::IQ3_S => block_iq3_s,
        GgmlType::IQ1_S => block_iq1_s,
        GgmlType::IQ1_M => block_iq1_m,
        GgmlType::IQ4_NL => block_iq4_nl,
        GgmlType::IQ4_XS => block_iq4_xs,
        GgmlType::MXFP4 => block_mxfp4,
        other => return Err(QuantError::Unsupported(other)),
    };
    if ty == GgmlType::F32 {
        f(src, dst);
        return Ok(());
    }
    for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(bs)) {
        f(b, y);
    }
    Ok(())
}

/// Types `dequantize` supports.
pub fn is_supported(ty: GgmlType) -> bool {
    let mut y = vec![0.0; ty.block_size() as usize];
    let b = vec![0u8; ty.type_size() as usize];
    dequantize(ty, &b, &mut y).is_ok()
}

// ---- OCP microscaling --------------------------------------------------------------------

/// E2M1 values times two (ggml `kvalues_fp4`); the E8M0 scale carries the missing half.
const FP4_X2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half of the E8M0 scale, `2^(e - 128)` (ggml `GGML_E8M0_TO_FP32_HALF`).
fn e8m0_half(e: u8) -> f32 {
    match e {
        0 | 1 => f32::from_bits(0x0020_0000 << e),
        _ => f32::from_bits((e as u32 - 1) << 23),
    }
}

/// One exponent byte and 16 bytes of nibbles: the low nibble of byte `j` is value `j`, the high
/// one value `j + 16`.
fn block_mxfp4(b: &[u8], y: &mut [f32]) {
    let d = e8m0_half(b[0]);
    for (j, &q) in b[1..17].iter().enumerate() {
        y[j] = FP4_X2[(q & 0x0f) as usize] as f32 * d;
        y[j + 16] = FP4_X2[(q >> 4) as usize] as f32 * d;
    }
}

// ---- 32-element blocks -------------------------------------------------------------------

fn block_q4_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as i32 - 8;
        let x1 = (qs[j] >> 4) as i32 - 8;
        y[j] = x0 as f32 * d;
        y[j + 16] = x1 as f32 * d;
    }
}

fn block_q8_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

fn block_iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

// ---- K-quants (256-element super-blocks) -------------------------------------------------

/// 6-bit scale and min `j` of a Q4_K/Q5_K block (`get_scale_min_k4`).
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn block_q4_k(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let min = half(b, 2);
    let scales = &b[4..16];
    let q = &b[16..144];
    for (n, j) in (0..QK_K).step_by(64).enumerate() {
        let (sc, m) = scale_min_k4(2 * n, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = scale_min_k4(2 * n + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        let q = &q[32 * n..32 * n + 32];
        for l in 0..32 {
            y[j + l] = d1 * (q[l] & 0xf) as f32 - m1;
            y[j + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
        }
    }
}

fn block_q5_k(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let min = half(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let ql = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for (n, j) in (0..QK_K).step_by(64).enumerate() {
        let (sc, m) = scale_min_k4(2 * n, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = scale_min_k4(2 * n + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        let ql = &ql[32 * n..32 * n + 32];
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[j + l] = d1 * ((ql[l] & 0xf) + h1) as f32 - m1;
            y[j + 32 + l] = d2 * ((ql[l] >> 4) + h2) as f32 - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn block_q6_k(b: &[u8], y: &mut [f32]) {
    let d = half(b, 208);
    for n in 0..2 {
        let ql = &b[64 * n..64 * n + 64];
        let qh = &b[128 + 32 * n..128 + 32 * n + 32];
        let sc = &b[192 + 8 * n..192 + 8 * n + 8];
        let y = &mut y[128 * n..128 * n + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            let s = |k: usize| (sc[is + k] as i8) as f32;
            y[l] = d * s(0) * q1 as f32;
            y[l + 32] = d * s(2) * q2 as f32;
            y[l + 64] = d * s(4) * q3 as f32;
            y[l + 96] = d * s(6) * q4 as f32;
        }
    }
}

fn block_q8_k(b: &[u8], y: &mut [f32]) {
    let d = f32::from_le_bytes(b[0..4].try_into().unwrap());
    for j in 0..QK_K {
        y[j] = d * (b[4 + j] as i8) as f32;
    }
}

// ---- IQ formats --------------------------------------------------------------------------

#[inline]
fn grid8(g: u64) -> [u8; 8] {
    g.to_le_bytes()
}

#[inline]
fn grid4(g: u32) -> [u8; 4] {
    g.to_le_bytes()
}

fn block_iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for ib32 in 0..QK_K / 32 {
        let o = 2 + 8 * ib32;
        let aux0 = &b[o..o + 4];
        let aux1 = le32(b, o + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = grid8(IQ2XXS_GRID[aux0[l] as usize]);
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..8 {
                y[j] = db * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

fn block_iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let scales = &b[66..74];
    for ib32 in 0..QK_K / 32 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let q = le16(b, 2 + 2 * (4 * ib32 + l));
            let grid = grid8(IQ2XS_GRID[(q & 511) as usize]);
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..8 {
                y[j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

fn block_iq2_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib32 in 0..QK_K / 32 {
        let db = [
            d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
            d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = grid8(IQ2S_GRID[idx]);
            let s = signs[4 * ib32 + l];
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..8 {
                y[j] = dl * grid[j] as f32 * sign(s, j);
            }
        }
    }
}

fn block_iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..66];
    for ib32 in 0..QK_K / 32 {
        let aux = le32(b, 66 + 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        let qs = &qs[8 * ib32..8 * ib32 + 8];
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = grid4(IQ3XXS_GRID[qs[2 * l] as usize]);
            let g2 = grid4(IQ3XXS_GRID[qs[2 * l + 1] as usize]);
            let y = &mut y[32 * ib32 + 8 * l..];
            for j in 0..4 {
                y[j] = db * g1[j] as f32 * sign(signs, j);
                y[j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
            }
        }
    }
}

fn block_iq3_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    for ib in 0..QK_K / 32 {
        // Two 32-element groups per scale byte.
        let sc = scales[ib / 2];
        let db = d * (1 + 2 * if ib % 2 == 0 { sc & 0xf } else { sc >> 4 }) as f32;
        let qs = &qs[8 * ib..8 * ib + 8];
        let h = qh[ib] as usize;
        for l in 0..4 {
            let g1 = grid4(IQ3S_GRID[qs[2 * l] as usize | ((h << (8 - 2 * l)) & 256)]);
            let g2 = grid4(IQ3S_GRID[qs[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)]);
            let s = signs[4 * ib + l];
            let y = &mut y[32 * ib + 8 * l..];
            for j in 0..4 {
                y[j] = db * g1[j] as f32 * sign(s, j);
                y[j + 4] = db * g2[j] as f32 * sign(s, j + 4);
            }
        }
    }
}

fn block_iq1_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..34];
    for ib in 0..QK_K / 32 {
        let qh = le16(b, 34 + 2 * ib) as usize;
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 {
            -IQ1_DELTA
        } else {
            IQ1_DELTA
        };
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
            let grid = grid8(IQ1S_GRID[idx]);
            let y = &mut y[32 * ib + 8 * l..];
            for j in 0..8 {
                y[j] = dl * ((grid[j] as i8) as f32 + delta);
            }
        }
    }
}

fn block_iq1_m(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [le16(b, 48), le16(b, 50), le16(b, 52), le16(b, 54)];
    let scale =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(scale);
    for ib in 0..QK_K / 32 {
        let s = sc[ib / 2] as usize;
        let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
        let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
        let (q, h) = (&qs[4 * ib..], &qh[2 * ib..]);
        let idx = [
            q[0] as usize | ((h[0] as usize) << 8 & 0x700),
            q[1] as usize | ((h[0] as usize) << 4 & 0x700),
            q[2] as usize | ((h[1] as usize) << 8 & 0x700),
            q[3] as usize | ((h[1] as usize) << 4 & 0x700),
        ];
        let dl = |x: u8| if x != 0 { -IQ1_DELTA } else { IQ1_DELTA };
        let delta = [
            dl(h[0] & 0x08),
            dl(h[0] & 0x80),
            dl(h[1] & 0x08),
            dl(h[1] & 0x80),
        ];
        for l in 0..4 {
            let grid = grid8(IQ1S_GRID[idx[l]]);
            let scale = if l < 2 { dl1 } else { dl2 };
            let y = &mut y[32 * ib + 8 * l..];
            for j in 0..8 {
                y[j] = scale * ((grid[j] as i8) as f32 + delta[l]);
            }
        }
    }
}

fn block_iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let scales_h = le16(b, 2) as u32;
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..QK_K / 32 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        let qs = &qs[16 * ib..16 * ib + 16];
        let y = &mut y[32 * ib..];
        for j in 0..16 {
            y[j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            y[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(test)]
mod tests;

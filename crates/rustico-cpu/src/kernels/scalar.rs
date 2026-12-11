//! Reference Q8_K dot products: the integer sums of `ggml_vec_dot_*_q8_K_generic`
//! (`ggml/src/ggml-cpu/quants.c`, llama.cpp, MIT, commit 5c28615b8), one super-block at a time.
//!
//! Each function first computes the exact integer sum of a super-block, then applies the float
//! scales; [`super::avx2`] computes the same integers and the same float operations.

// Index loops mirror the C code line by line, which keeps the port auditable against ggml.
#![allow(clippy::needless_range_loop)]

use rustico_gguf::GgmlType;
use rustico_quant::f16_to_f32;
use rustico_quant::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};

use super::{BlockQ8K, DotFn};

/// Bytes of one super-block of 256 values.
pub(crate) const B_IQ2_XXS: usize = 66;
pub(crate) const B_IQ2_XS: usize = 74;
pub(crate) const B_IQ2_S: usize = 82;
pub(crate) const B_IQ3_XXS: usize = 98;
pub(crate) const B_IQ3_S: usize = 110;
pub(crate) const B_IQ1_M: usize = 56;
pub(crate) const B_Q4_K: usize = 144;
pub(crate) const B_Q5_K: usize = 176;
pub(crate) const B_Q6_K: usize = 210;
pub(crate) const B_IQ4_XS: usize = 136;

pub fn dot_fn(ty: GgmlType) -> Option<DotFn> {
    Some(match ty {
        GgmlType::IQ2_XXS => iq2_xxs,
        GgmlType::IQ2_XS => iq2_xs,
        GgmlType::IQ2_S => iq2_s,
        GgmlType::IQ3_XXS => iq3_xxs,
        GgmlType::IQ3_S => iq3_s,
        GgmlType::IQ1_M => iq1_m,
        GgmlType::Q4_K => q4_k,
        GgmlType::Q5_K => q5_k,
        GgmlType::Q6_K => q6_k,
        GgmlType::IQ4_XS => iq4_xs,
        _ => return None,
    })
}

pub(crate) fn f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

pub(crate) fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

pub(crate) fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `Σ_j grid[j] · q8[j] · (±1 by bit j of signs)` over 8 values.
fn signed8(grid: u64, signs: u8, q8: &[i8]) -> i32 {
    let g = grid.to_le_bytes();
    (0..8)
        .map(|j| {
            let v = g[j] as i32 * q8[j] as i32;
            if signs & (1 << j) != 0 { -v } else { v }
        })
        .sum()
}

pub(crate) fn iq2_xxs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ2_XXS).zip(y) {
        let d = f16(x, 0) * y.d;
        let mut bsum = 0i32;
        for ib in 0..8 {
            let q = &x[2 + 8 * ib..2 + 8 * ib + 8];
            let aux1 = u32_at(q, 4);
            let ls = 2 * (aux1 >> 28) as i32 + 1;
            let mut sumi = 0;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let q8 = &y.qs[32 * ib + 8 * l..];
                sumi += signed8(IQ2XXS_GRID[q[l] as usize], signs, q8);
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub(crate) fn iq2_xs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ2_XS).zip(y) {
        let d = f16(x, 0) * y.d;
        let mut bsum = 0i32;
        for ib in 0..8 {
            let sc = x[66 + ib];
            let ls = [2 * (sc & 0xf) as i32 + 1, 2 * (sc >> 4) as i32 + 1];
            for half in 0..2 {
                let mut sumi = 0;
                for l in 2 * half..2 * half + 2 {
                    let q2 = u16_at(x, 2 + 2 * (4 * ib + l));
                    let signs = KSIGNS_IQ2XS[(q2 >> 9) as usize];
                    let q8 = &y.qs[32 * ib + 8 * l..];
                    sumi += signed8(IQ2XS_GRID[(q2 & 511) as usize], signs, q8);
                }
                bsum += sumi * ls[half];
            }
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub(crate) fn iq2_s(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ2_S).zip(y) {
        let d = f16(x, 0) * y.d;
        let (qs, qh, scales) = (&x[2..66], &x[66..74], &x[74..82]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let ls = [
                1 + 2 * (scales[ib] & 0xf) as i32,
                1 + 2 * (scales[ib] >> 4) as i32,
            ];
            for half in 0..2 {
                let mut sumi = 0;
                for l in 2 * half..2 * half + 2 {
                    let idx = qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300);
                    let signs = qs[32 + 4 * ib + l];
                    sumi += signed8(IQ2S_GRID[idx], signs, &y.qs[32 * ib + 8 * l..]);
                }
                bsum += ls[half] * sumi;
            }
        }
        sumf += d * bsum as f32;
    }
    0.125 * sumf
}

pub(crate) fn iq3_xxs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ3_XXS).zip(y) {
        let d = f16(x, 0) * y.d;
        let (q3, gas) = (&x[2..66], &x[66..98]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32_at(gas, 4 * ib);
            let ls = 2 * (aux >> 28) as i32 + 1;
            let mut sumi = 0;
            for l in 0..4 {
                let g = IQ3XXS_GRID[q3[8 * ib + 2 * l] as usize] as u64
                    | (IQ3XXS_GRID[q3[8 * ib + 2 * l + 1] as usize] as u64) << 32;
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                sumi += signed8(g, signs, &y.qs[32 * ib + 8 * l..]);
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    0.25 * sumf
}

pub(crate) fn iq3_s(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ3_S).zip(y) {
        let d = f16(x, 0) * y.d;
        let (qs, qh, signs, scales) = (&x[2..66], &x[66..74], &x[74..106], &x[106..110]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let ls = 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 + 1;
            let h = qh[ib] as usize;
            let mut sumi = 0;
            for l in 0..4 {
                let i1 = qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
                let i2 = qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
                let g = IQ3S_GRID[i1] as u64 | (IQ3S_GRID[i2] as u64) << 32;
                sumi += signed8(g, signs[4 * ib + l], &y.qs[32 * ib + 8 * l..]);
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum as f32;
    }
    sumf
}

/// The f16 super-block scale of IQ1_M, spread over the top nibbles of its 4 scale words.
pub(crate) fn iq1m_scale(sc: &[u8]) -> f32 {
    let s = |i: usize| u16_at(sc, 2 * i);
    f16_to_f32((s(0) >> 12) | ((s(1) >> 8) & 0x00f0) | ((s(2) >> 4) & 0x0f00) | (s(3) & 0xf000))
}

/// Grid index and delta sign of group `l` (8 values) of an IQ1_M sub-block.
pub(crate) fn iq1m_group(qs: &[u8], qh: &[u8], l: usize) -> (usize, i32) {
    let h = qh[l / 2] as usize;
    let idx = qs[l] as usize | ((h << (8 - 4 * (l % 2))) & 0x700);
    let mask = if l.is_multiple_of(2) { 0x08 } else { 0x80 };
    (idx, if h & mask != 0 { -1 } else { 1 })
}

/// Scales of the two halves of IQ1_M sub-block `ib`.
pub(crate) fn iq1m_ls(sc: &[u8], ib: usize) -> [i32; 2] {
    let w = u16_at(sc, 2 * (ib / 2)) as i32;
    let sh = 6 * (ib % 2);
    [2 * ((w >> sh) & 7) + 1, 2 * ((w >> (sh + 3)) & 7) + 1]
}

pub(crate) fn iq1_m(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ1_M).zip(y) {
        let (qs, qh, sc) = (&x[0..32], &x[32..48], &x[48..56]);
        let (mut sumi1, mut sumi2) = (0i32, 0i32);
        for ib in 0..8 {
            let ls = iq1m_ls(sc, ib);
            for l in 0..4 {
                let (idx, delta) = iq1m_group(&qs[4 * ib..], &qh[2 * ib..], l);
                let g = IQ1S_GRID[idx].to_le_bytes();
                let q8 = &y.qs[32 * ib + 8 * l..32 * ib + 8 * l + 8];
                let lsum1: i32 = (0..8).map(|j| q8[j] as i32 * g[j] as i8 as i32).sum();
                let lsum2: i32 = q8.iter().map(|&v| v as i32).sum();
                sumi1 += ls[l / 2] * lsum1;
                sumi2 += ls[l / 2] * lsum2 * delta;
            }
        }
        sumf += iq1m_scale(sc) * y.d * (sumi1 as f32 + 0.125 * sumi2 as f32);
    }
    sumf
}

/// The 8 six-bit scales and mins of a Q4_K super-block.
pub(crate) fn q4k_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        if j < 4 {
            sc[j] = s[j] & 63;
            mn[j] = s[j + 4] & 63;
        } else {
            sc[j] = (s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4);
            mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        }
    }
    (sc, mn)
}

pub(crate) fn q4_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_Q4_K).zip(y) {
        let (sc, mn) = q4k_scales(&x[4..16]);
        let q4 = &x[16..144];
        let mut sumi = 0i32;
        for j in 0..4 {
            let (mut lo, mut hi) = (0i32, 0i32);
            for l in 0..32 {
                let b = q4[32 * j + l];
                lo += (b & 0xf) as i32 * y.qs[64 * j + l] as i32;
                hi += (b >> 4) as i32 * y.qs[64 * j + 32 + l] as i32;
            }
            sumi += sc[2 * j] as i32 * lo + sc[2 * j + 1] as i32 * hi;
        }
        let mins: i32 = (0..16).map(|k| y.bsums[k] as i32 * mn[k / 2] as i32).sum();
        let d = f16(x, 0) * y.d;
        let dmin = f16(x, 2) * y.d;
        sumf += d * sumi as f32 - dmin * mins as f32;
    }
    sumf
}

pub(crate) fn q5_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_Q5_K).zip(y) {
        let (sc, mn) = q4k_scales(&x[4..16]);
        let (qh, ql) = (&x[16..48], &x[48..176]);
        let mut sumi = 0i32;
        for j in 0..4 {
            let (mut lo, mut hi) = (0i32, 0i32);
            for l in 0..32 {
                let b = ql[32 * j + l];
                let h = qh[l] >> (2 * j);
                let v0 = (b & 0xf) as i32 + (((h & 1) as i32) << 4);
                let v1 = (b >> 4) as i32 + ((((h >> 1) & 1) as i32) << 4);
                lo += v0 * y.qs[64 * j + l] as i32;
                hi += v1 * y.qs[64 * j + 32 + l] as i32;
            }
            sumi += sc[2 * j] as i32 * lo + sc[2 * j + 1] as i32 * hi;
        }
        let mins: i32 = (0..16).map(|k| y.bsums[k] as i32 * mn[k / 2] as i32).sum();
        let d = f16(x, 0) * y.d;
        let dmin = f16(x, 2) * y.d;
        sumf += d * sumi as f32 - dmin * mins as f32;
    }
    sumf
}

pub(crate) fn q6_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_Q6_K).zip(y) {
        let (ql, qh, sc) = (&x[0..128], &x[128..192], &x[192..208]);
        let mut sumi = 0i32;
        for half in 0..2 {
            let (ql, qh, sc) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..]);
            let q8 = &y.qs[128 * half..];
            for l in 0..32 {
                let is = l / 16;
                let h = qh[l];
                let q1 = ((ql[l] & 0xf) | ((h & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xf) | (((h >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                sumi += sc[is] as i8 as i32 * q1 * q8[l] as i32;
                sumi += sc[is + 2] as i8 as i32 * q2 * q8[l + 32] as i32;
                sumi += sc[is + 4] as i8 as i32 * q3 * q8[l + 64] as i32;
                sumi += sc[is + 6] as i8 as i32 * q4 * q8[l + 96] as i32;
            }
        }
        sumf += f16(x, 208) * y.d * sumi as f32;
    }
    sumf
}

pub(crate) fn iq4_xs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (x, y) in row.chunks_exact(B_IQ4_XS).zip(y) {
        let sh = u16_at(x, 2) as i32;
        let (sl, qs) = (&x[4..8], &x[8..136]);
        let mut sumi = 0i32;
        for ib in 0..8 {
            let ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                | (((sh >> (2 * ib)) & 3) << 4))
                - 32;
            let (mut lo, mut hi) = (0i32, 0i32);
            for j in 0..16 {
                let b = qs[16 * ib + j];
                lo += KVALUES_IQ4NL[(b & 0xf) as usize] as i32 * y.qs[32 * ib + j] as i32;
                hi += KVALUES_IQ4NL[(b >> 4) as usize] as i32 * y.qs[32 * ib + 16 + j] as i32;
            }
            sumi += ls * (lo + hi);
        }
        sumf += f16(x, 0) * y.d * sumi as f32;
    }
    sumf
}

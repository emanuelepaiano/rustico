//! AVX2 Q8_K dot products: the integer sums of [`super::scalar`] with 256-bit vectors, after
//! `ggml_vec_dot_*_q8_K` in `ggml/src/ggml-cpu/arch/x86/quants.c` (llama.cpp, MIT, commit
//! 5c28615b8).
//!
//! Each group of 8 weights is a grid row (unsigned bytes, fetched with AVX2 gathers: 2× faster
//! than assembling them with inserts on the reference CPU) plus 8 signs. As in ggml the signs go
//! on the activations (expanded from the sign bits with a byte shuffle, applied as `x ^ m − m`), then `_mm256_maddubs_epi16` multiplies the unsigned
//! grid bytes (≤ 62) by them (|q8| ≤ 127: no saturation) and `_mm256_madd_epi16` applies the
//! sub-block scales. All sums are exact integers, so the results equal the scalar ones bit for bit.

use rustico_gguf::GgmlType;

use super::scalar::{self, B_IQ1_M, B_IQ2_S, B_IQ2_XS, B_IQ2_XXS, B_IQ3_S, B_IQ3_XXS, B_Q4_K};
use super::{BlockQ8K, DotFn};
use rustico_quant::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_fn(_: GgmlType) -> Option<DotFn> {
    None
}

#[cfg(target_arch = "x86_64")]
pub fn dot_fn(ty: GgmlType) -> Option<DotFn> {
    if !available() {
        return None;
    }
    Some(match ty {
        GgmlType::IQ2_XXS => x86::iq2_xxs,
        GgmlType::IQ2_XS => x86::iq2_xs,
        GgmlType::IQ2_S => x86::iq2_s,
        GgmlType::IQ3_XXS => x86::iq3_xxs,
        GgmlType::IQ3_S => x86::iq3_s,
        GgmlType::IQ1_M => x86::iq1_m,
        GgmlType::Q4_K => x86::q4_k,
        GgmlType::Q5_K => x86::q5_k,
        GgmlType::Q6_K => x86::q6_k,
        GgmlType::IQ4_XS => x86::iq4_xs,
        _ => return None,
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    /// Safe entry points: [`super::dot_fn`] hands them out only after checking AVX2 and FMA.
    macro_rules! entry {
        ($name:ident, $imp:ident) => {
            pub(super) fn $name(row: &[u8], y: &[BlockQ8K]) -> f32 {
                // SAFETY: only reachable through `dot_fn`, which checked that the CPU has AVX2
                // and FMA.
                unsafe { $imp(row, y) }
            }
        };
    }
    entry!(iq2_xxs, iq2_xxs_avx2);
    entry!(iq2_xs, iq2_xs_avx2);
    entry!(iq2_s, iq2_s_avx2);
    entry!(iq3_xxs, iq3_xxs_avx2);
    entry!(iq3_s, iq3_s_avx2);
    entry!(iq1_m, iq1_m_avx2);
    entry!(q4_k, q4_k_avx2);
    entry!(q5_k, q5_k_avx2);
    entry!(q6_k, q6_k_avx2);
    entry!(iq4_xs, iq4_xs_avx2);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01));
        _mm_cvtsi128_si32(s)
    }

    /// The 32 activations of sub-block `ib`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn q8_at(y: &BlockQ8K, ib: usize) -> __m256i {
        // SAFETY: `qs` has 256 bytes and ib < 8: the 32 bytes at 32·ib are in bounds.
        unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(32 * ib) as *const __m256i) }
    }

    /// Scales `lo` for the first 16 values (low lane), `hi` for the last 16.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn scales2(lo: i32, hi: i32) -> __m256i {
        _mm256_set_m128i(_mm_set1_epi16(hi as i16), _mm_set1_epi16(lo as i16))
    }

    /// Signs of 32 values (4 sign bytes, bit j of byte k for value 8k + j) as `0xff` (negative)
    /// or `0` bytes: `x ^ m − m` negates the bytes where `m` is set.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sign_mask(bits: u32) -> __m256i {
        let mask1 = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let mask2 = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let v = _mm256_and_si256(
            _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), mask1),
            mask2,
        );
        _mm256_cmpeq_epi8(v, mask2)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn apply_signs(q8: __m256i, m: __m256i) -> __m256i {
        _mm256_sub_epi8(_mm256_xor_si256(q8, m), m)
    }

    /// The 4 sign bytes of a sub-block from 4 seven-bit `ksigns` indices packed in `aux`.
    #[inline]
    fn ksigns4(aux: u32) -> u32 {
        (0..4).fold(0, |a, l| {
            a | (KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32) << (8 * l)
        })
    }

    /// 4 rows of a u64 grid at the i32 indices of `idx`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather64(grid: &[u64], idx: __m128i) -> __m256i {
        // SAFETY: the caller's indices are < grid.len().
        unsafe { _mm256_i32gather_epi64::<8>(grid.as_ptr() as *const i64, idx) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq2_xxs_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ2_XXS).zip(y) {
            let d = scalar::f16(x, 0) * y.d;
            let xp = x.as_ptr();
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                // SAFETY: a block has 66 bytes, sub-block ib at 2 + 8·ib (8 bytes); grid
                // indices are bytes (< 256 rows).
                unsafe {
                    let q = xp.add(2 + 8 * ib);
                    let aux1 = (q.add(4) as *const u32).read_unaligned();
                    let idx =
                        _mm_cvtepu8_epi32(_mm_cvtsi32_si128((q as *const i32).read_unaligned()));
                    let g = gather64(&IQ2XXS_GRID, idx);
                    let q8 = apply_signs(q8_at(y, ib), sign_mask(ksigns4(aux1)));
                    let ls = 2 * (aux1 >> 28) as i16 + 1;
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8), _mm256_set1_epi16(ls));
                    acc = _mm256_add_epi32(acc, p);
                }
            }
            sumf += d * hsum(acc) as f32;
        }
        0.125 * sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq2_xs_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let m511 = _mm_set1_epi32(511);
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ2_XS).zip(y) {
            let d = scalar::f16(x, 0) * y.d;
            let xp = x.as_ptr();
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                // SAFETY: a block has 74 bytes: qs at 2 (32 u16), scales at 66 (8); indices
                // are masked to < 512 rows.
                unsafe {
                    let q2 = _mm_loadl_epi64(xp.add(2 + 8 * ib) as *const __m128i);
                    let q2 = _mm_cvtepu16_epi32(q2);
                    let g = gather64(&IQ2XS_GRID, _mm_and_si128(q2, m511));
                    let mut qa = [0u32; 4];
                    _mm_storeu_si128(qa.as_mut_ptr() as *mut __m128i, _mm_srli_epi32(q2, 9));
                    let signs = (0..4).fold(0u32, |a, l| {
                        a | (KSIGNS_IQ2XS[qa[l] as usize] as u32) << (8 * l)
                    });
                    let q8 = apply_signs(q8_at(y, ib), sign_mask(signs));
                    let sc = *xp.add(66 + ib);
                    let ls = scales2(2 * (sc & 0xf) as i32 + 1, 2 * (sc >> 4) as i32 + 1);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8), ls));
                }
            }
            sumf += d * hsum(acc) as f32;
        }
        0.125 * sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq2_s_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let shift = _mm_setr_epi32(8, 6, 4, 2);
        let m300 = _mm_set1_epi32(0x300);
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ2_S).zip(y) {
            let d = scalar::f16(x, 0) * y.d;
            let xp = x.as_ptr();
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                // SAFETY: a block has 82 bytes: qs at 2 (32 index bytes, then 32 sign bytes),
                // qh at 66 (8), scales at 74 (8); indices are < 1024 rows.
                unsafe {
                    let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        (xp.add(2 + 4 * ib) as *const i32).read_unaligned(),
                    ));
                    let hi = _mm_and_si128(
                        _mm_sllv_epi32(_mm_set1_epi32(*xp.add(66 + ib) as i32), shift),
                        m300,
                    );
                    let g = gather64(&IQ2S_GRID, _mm_or_si128(lo, hi));
                    let signs = (xp.add(34 + 4 * ib) as *const u32).read_unaligned();
                    let q8 = apply_signs(q8_at(y, ib), sign_mask(signs));
                    let sc = *xp.add(74 + ib);
                    let ls = scales2(1 + 2 * (sc & 0xf) as i32, 1 + 2 * (sc >> 4) as i32);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8), ls));
                }
            }
            sumf += d * hsum(acc) as f32;
        }
        0.125 * sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq3_xxs_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let grid = IQ3XXS_GRID.as_ptr() as *const i32;
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ3_XXS).zip(y) {
            let d = scalar::f16(x, 0) * y.d;
            let xp = x.as_ptr();
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                // SAFETY: a block has 98 bytes: grid indices at 2 (64 bytes), scales and signs at
                // 66 (8 u32); indices are bytes (< 256 rows).
                unsafe {
                    let idx =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64(xp.add(2 + 8 * ib) as *const __m128i));
                    let g = _mm256_i32gather_epi32::<4>(grid, idx);
                    let aux = (xp.add(66 + 4 * ib) as *const u32).read_unaligned();
                    let q8 = apply_signs(q8_at(y, ib), sign_mask(ksigns4(aux)));
                    let ls = 2 * (aux >> 28) as i16 + 1;
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8), _mm256_set1_epi16(ls));
                    acc = _mm256_add_epi32(acc, p);
                }
            }
            sumf += d * hsum(acc) as f32;
        }
        0.25 * sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq3_s_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let idx_shift = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
        let idx_mask = _mm256_set1_epi32(256);
        let grid = IQ3S_GRID.as_ptr();
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ3_S).zip(y) {
            let d = scalar::f16(x, 0) * y.d;
            let xp = x.as_ptr();
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                // SAFETY: a block has 110 bytes: qs at 2 (64), qh at 66 (8), signs at 74 (32),
                // scales at 106 (4); ib < 8 keeps every offset below in its field.
                unsafe {
                    let qs = _mm_loadl_epi64(xp.add(2 + 8 * ib) as *const __m128i);
                    let hi = _mm256_and_si256(
                        _mm256_sllv_epi32(_mm256_set1_epi32(*xp.add(66 + ib) as i32), idx_shift),
                        idx_mask,
                    );
                    let idx = _mm256_or_si256(hi, _mm256_cvtepu8_epi32(qs));
                    let g = _mm256_i32gather_epi32::<4>(grid as *const i32, idx);
                    let signs = (xp.add(74 + 4 * ib) as *const u32).read_unaligned();
                    let q8 = apply_signs(q8_at(y, ib), sign_mask(signs));
                    let ls = 2 * ((*xp.add(106 + ib / 2) >> (4 * (ib % 2))) & 0xf) as i16 + 1;
                    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8), _mm256_set1_epi16(ls));
                    acc = _mm256_add_epi32(acc, p);
                }
            }
            sumf += d * hsum(acc) as f32;
        }
        sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq1_m_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let ones = _mm256_set1_epi8(1);
        // Group l of a sub-block: qh byte l / 2, index shift 8 (even l) or 4, delta bit 0x08 or
        // 0x80.
        let dup = _mm_setr_epi8(0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shift = _mm_setr_epi32(8, 4, 8, 4);
        let m700 = _mm_set1_epi32(0x700);
        let dbit = _mm_setr_epi32(8, 0x80, 8, 0x80);
        // Group l of 8 values = i16 lanes 4l .. 4l + 4: each i32 delta lane spread over 4.
        let spread = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_IQ1_M).zip(y) {
            let xp = x.as_ptr();
            let (mut acc1, mut acc2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for ib in 0..8 {
                // SAFETY: a block has 56 bytes: qs at 0 (32, 4 per sub-block), qh at 32 (16, 2
                // per sub-block), scales at 48 (8); the indices are 11 bits (< 2048 grid rows).
                unsafe {
                    let qs = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        (xp.add(4 * ib) as *const i32).read_unaligned(),
                    ));
                    let qh2 = (xp.add(32 + 2 * ib) as *const u16).read_unaligned() as i32;
                    let h = _mm_cvtepu8_epi32(_mm_shuffle_epi8(_mm_cvtsi32_si128(qh2), dup));
                    let idx = _mm_or_si128(qs, _mm_and_si128(_mm_sllv_epi32(h, shift), m700));
                    // Grid values −1, 0, 1, shifted to 0, 1, 2 for the unsigned operand.
                    let g = _mm256_add_epi8(gather64(&IQ1S_GRID, idx), ones);
                    // −1 where the group's delta is negative, else 1 (both i16 halves of an i32
                    // per group).
                    let neg = _mm_cmpeq_epi32(_mm_and_si128(h, dbit), dbit);
                    let dl = _mm_or_si128(neg, _mm_set1_epi32(0x0001_0001));
                    let dl = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(dl), spread);
                    let q8 = q8_at(y, ib);
                    // Pair sums: |s| ≤ 254, |p| ≤ 508: exact in i16.
                    let s = _mm256_maddubs_epi16(ones, q8);
                    let p = _mm256_sub_epi16(_mm256_maddubs_epi16(g, q8), s);
                    let ls = scalar::iq1m_ls(&x[48..56], ib);
                    let sc = scales2(ls[0], ls[1]);
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p, sc));
                    let sd = _mm256_sign_epi16(s, dl);
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(sd, sc));
                }
            }
            let (sumi1, sumi2) = (hsum(acc1), hsum(acc2));
            sumf += scalar::iq1m_scale(&x[48..56]) * y.d * (sumi1 as f32 + 0.125 * sumi2 as f32);
        }
        sumf
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn q4_k_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let m4 = _mm256_set1_epi8(0xf);
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(B_Q4_K).zip(y) {
            let (sc, mn) = scalar::q4k_scales(&x[4..16]);
            let q4 = &x[16..144];
            let mut acc = _mm256_setzero_si256();
            for j in 0..4 {
                // SAFETY: q4 has 128 bytes, j < 4: bytes 32·j .. 32·j + 32 are in bounds.
                let bits = unsafe { _mm256_loadu_si256(q4.as_ptr().add(32 * j) as *const __m256i) };
                let lo = _mm256_and_si256(bits, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let pl = _mm256_maddubs_epi16(lo, q8_at(y, 2 * j));
                let ph = _mm256_maddubs_epi16(hi, q8_at(y, 2 * j + 1));
                let pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * j] as i16));
                let ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * j + 1] as i16));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(pl, ph));
            }
            let sumi = hsum(acc);
            let mins: i32 = (0..16).map(|k| y.bsums[k] as i32 * mn[k / 2] as i32).sum();
            let d = scalar::f16(x, 0) * y.d;
            let dmin = scalar::f16(x, 2) * y.d;
            sumf += d * sumi as f32 - dmin * mins as f32;
        }
        sumf
    }

    /// Q5_K: Q4_K plus the fifth bit, `qh` bit `2j` (low nibbles) and `2j + 1` (high) of group `j`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q5_k_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let (m4, m16) = (_mm256_set1_epi8(0xf), _mm256_set1_epi8(0x10));
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(scalar::B_Q5_K).zip(y) {
            let (sc, mn) = scalar::q4k_scales(&x[4..16]);
            let (qh, ql) = (&x[16..48], &x[48..176]);
            // SAFETY: qh has 32 bytes.
            let h = unsafe { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) };
            let mut acc = _mm256_setzero_si256();
            for j in 0..4 {
                // SAFETY: ql has 128 bytes, j < 4: bytes 32·j .. 32·j + 32 are in bounds.
                let bits = unsafe { _mm256_loadu_si256(ql.as_ptr().add(32 * j) as *const __m256i) };
                let h0 = _mm256_srl_epi16(h, _mm_cvtsi32_si128(2 * j as i32));
                let h1 = _mm256_srl_epi16(h, _mm_cvtsi32_si128(2 * j as i32 + 1));
                let lo = _mm256_or_si256(
                    _mm256_and_si256(bits, m4),
                    _mm256_and_si256(_mm256_slli_epi16(h0, 4), m16),
                );
                let hi = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4),
                    _mm256_and_si256(_mm256_slli_epi16(h1, 4), m16),
                );
                let pl = _mm256_maddubs_epi16(lo, q8_at(y, 2 * j));
                let ph = _mm256_maddubs_epi16(hi, q8_at(y, 2 * j + 1));
                let pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * j] as i16));
                let ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * j + 1] as i16));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(pl, ph));
            }
            let sumi = hsum(acc);
            let mins: i32 = (0..16).map(|k| y.bsums[k] as i32 * mn[k / 2] as i32).sum();
            let d = scalar::f16(x, 0) * y.d;
            let dmin = scalar::f16(x, 2) * y.d;
            sumf += d * sumi as f32 - dmin * mins as f32;
        }
        sumf
    }

    /// Q6_K: `Σ sc·(q − 32)·y = Σ sc·q·y − 32·Σ sc·bsums` with `q` unsigned 6-bit.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn q6_k_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let (m4, m30) = (_mm256_set1_epi8(0xf), _mm256_set1_epi8(0x30));
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(scalar::B_Q6_K).zip(y) {
            let (ql, qh, sc) = (&x[0..128], &x[128..192], &x[192..208]);
            let mut acc = _mm256_setzero_si256();
            for half in 0..2 {
                // SAFETY: ql has 128 bytes and qh 64; half < 2: the 64 + 32 bytes read are in bounds.
                let (a, b, h) = unsafe {
                    (
                        _mm256_loadu_si256(ql.as_ptr().add(64 * half) as *const __m256i),
                        _mm256_loadu_si256(ql.as_ptr().add(64 * half + 32) as *const __m256i),
                        _mm256_loadu_si256(qh.as_ptr().add(32 * half) as *const __m256i),
                    )
                };
                let q = [
                    _mm256_or_si256(
                        _mm256_and_si256(a, m4),
                        _mm256_and_si256(_mm256_slli_epi16(h, 4), m30),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(b, m4),
                        _mm256_and_si256(_mm256_slli_epi16(h, 2), m30),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(a, 4), m4),
                        _mm256_and_si256(h, m30),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(b, 4), m4),
                        _mm256_and_si256(_mm256_srli_epi16(h, 2), m30),
                    ),
                ];
                for (m, q) in q.into_iter().enumerate() {
                    let k = 8 * half + 2 * m;
                    let p = _mm256_maddubs_epi16(q, q8_at(y, 4 * half + m));
                    let p =
                        _mm256_madd_epi16(p, scales2(sc[k] as i8 as i32, sc[k + 1] as i8 as i32));
                    acc = _mm256_add_epi32(acc, p);
                }
            }
            let off: i32 = (0..16)
                .map(|k| y.bsums[k] as i32 * sc[k] as i8 as i32)
                .sum();
            let sumi = hsum(acc) - 32 * off;
            sumf += scalar::f16(x, 208) * y.d * sumi as f32;
        }
        sumf
    }

    /// IQ4_XS: the 16-entry value table by `pshufb`, products with `|w|` and `sign(y, w)`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn iq4_xs_avx2(row: &[u8], y: &[BlockQ8K]) -> f32 {
        let m4 = _mm_set1_epi8(0xf);
        // SAFETY: the table has 16 bytes.
        let tab = unsafe {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(
                rustico_quant::tables::KVALUES_IQ4NL.as_ptr() as *const __m128i,
            ))
        };
        let mut sumf = 0f32;
        for (x, y) in row.chunks_exact(scalar::B_IQ4_XS).zip(y) {
            let sh = scalar::u16_at(x, 2) as i32;
            let (sl, qs) = (&x[4..8], &x[8..136]);
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                    | (((sh >> (2 * ib)) & 3) << 4))
                    - 32;
                // SAFETY: qs has 128 bytes, ib < 8: 16 bytes at 16·ib are in bounds.
                let bits = unsafe { _mm_loadu_si128(qs.as_ptr().add(16 * ib) as *const __m128i) };
                let lo = _mm_and_si128(bits, m4);
                let hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4);
                let w = _mm256_shuffle_epi8(tab, _mm256_set_m128i(hi, lo));
                let p =
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8_at(y, ib), w));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(ls as i16)));
            }
            sumf += scalar::f16(x, 0) * y.d * hsum(acc) as f32;
        }
        sumf
    }
}

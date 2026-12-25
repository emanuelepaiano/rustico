//! AVX-512 VNNI dot products of the K types (Q4_K, Q5_K, Q6_K) with up to 8 tokens at once.
//!
//! A super-block is decoded once, to 4 vectors of 64 unsigned bytes and the scales of its 16
//! groups of 16 values. Each token then costs 4 `vpdpbusd`, whose sums of 4 products fit in 16
//! bits (at most 4 · 63 · 127), 2 packs and 2 `vpdpwssd` with the scales. The integers are those
//! of [`super::scalar`] and so are the float operations: the results are **bit-identical**.

use std::arch::x86_64::*;

use super::scalar::{self, B_Q4_K, B_Q5_K, B_Q6_K};
use super::{BlockQ8K, QK_K};

/// A decoded super-block.
struct Decoded {
    /// The weights in order, unsigned.
    w: [__m512i; 4],
    /// Scales of the groups in the order [`_mm512_packs_epi32`] leaves them.
    s: [__m512i; 2],
    /// What the sums of 16 activations are multiplied by to undo the offsets.
    m: __m256i,
}

/// The scales of groups `from..from + 8`: lane `i` holds group `i` of the first vector, then
/// group `i` of the second.
#[inline]
#[target_feature(enable = "avx512f")]
fn pack_scales(s: &[i16; 16], from: usize) -> __m512i {
    let r = |k: usize| (s[from + k] as u16 as u64 * 0x0001_0001_0001_0001) as i64;
    _mm512_setr_epi64(r(0), r(4), r(1), r(5), r(2), r(6), r(3), r(7))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn decoded(w: [__m512i; 4], s: &[i16; 16], m: &[i16; 16]) -> Decoded {
    // SAFETY: `m` is 32 bytes.
    let m = unsafe { _mm256_loadu_si256(m.as_ptr().cast()) };
    Decoded {
        w,
        s: [pack_scales(s, 0), pack_scales(s, 8)],
        m,
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(b: &[u8], at: usize) -> __m256i {
    let b: &[u8; 32] = b[at..at + 32].first_chunk().unwrap();
    // SAFETY: 32 bytes.
    unsafe { _mm256_loadu_si256(b.as_ptr().cast()) }
}

/// 64 values from 32 bytes: the low nibbles, then the high ones.
#[inline]
#[target_feature(enable = "avx512f,avx2")]
fn nibbles(v: __m256i) -> __m512i {
    let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v), _mm256_srli_epi16::<4>(v));
    _mm512_and_si512(v, _mm512_set1_epi32(0x0f0f_0f0f))
}

/// The six-bit scales and mins of Q4_K and Q5_K, one per group of 16.
#[inline]
fn scales_mins(x: &[u8]) -> ([i16; 16], [i16; 16]) {
    let (sc, mn) = scalar::q4k_scales(&x[4..16]);
    (
        std::array::from_fn(|k| sc[k / 2] as i16),
        std::array::from_fn(|k| mn[k / 2] as i16),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
fn decode_q4(x: &[u8]) -> Decoded {
    let (s, m) = scales_mins(x);
    let w = [16, 48, 80, 112].map(|at| nibbles(load(x, at)));
    decoded(w, &s, &m)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
fn decode_q5(x: &[u8]) -> Decoded {
    let (s, m) = scales_mins(x);
    let h = load(x, 16);
    let high = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h), _mm256_srli_epi16::<1>(h));
    let w = [0, 1, 2, 3].map(|j| {
        let v = nibbles(load(x, 48 + 32 * j));
        // bit 2j of `h` for the low nibbles, 2j + 1 for the high ones
        let bit = _mm512_test_epi8_mask(high, _mm512_set1_epi8(1 << (2 * j)));
        _mm512_mask_add_epi8(v, bit, v, _mm512_set1_epi8(16))
    });
    decoded(w, &s, &m)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
fn decode_q6(x: &[u8]) -> Decoded {
    let s: [i16; 16] = std::array::from_fn(|k| x[192 + k] as i8 as i16);
    let m30 = _mm512_set1_epi8(0x30);
    let join = |a, b| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b);
    let mut w = [_mm512_setzero_si512(); 4];
    for half in 0..2 {
        let v = join(load(x, 64 * half), load(x, 64 * half + 32));
        let h = load(x, 128 + 32 * half);
        // two bits of `h` each, brought to bits 4 and 5
        let lo = join(_mm256_slli_epi16::<4>(h), _mm256_slli_epi16::<2>(h));
        let hi = join(h, _mm256_srli_epi16::<2>(h));
        let m4 = _mm512_set1_epi8(0xf);
        w[2 * half] = _mm512_or_si512(_mm512_and_si512(v, m4), _mm512_and_si512(lo, m30));
        w[2 * half + 1] = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<4>(v), m4),
            _mm512_and_si512(hi, m30),
        );
    }
    decoded(w, &s, &s)
}

/// The weighted sum of a super-block and the sum of the offsets, each still in 8 parts.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
fn sums(b: &Decoded, y: &BlockQ8K) -> (__m256i, __m256i) {
    const { assert!(QK_K == 256) };
    let zero = _mm512_setzero_si512();
    // SAFETY: `qs` is 256 bytes and `j` is below 4.
    let q = |j: usize| unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(64 * j).cast()) };
    let p = |j: usize| _mm512_dpbusd_epi32(zero, b.w[j], q(j));
    let acc = _mm512_madd_epi16(_mm512_packs_epi32(p(0), p(1)), b.s[0]);
    let acc = _mm512_dpwssd_epi32(acc, _mm512_packs_epi32(p(2), p(3)), b.s[1]);
    // SAFETY: `bsums` is 16 i16.
    let bs = unsafe { _mm256_loadu_si256(y.bsums.as_ptr().cast()) };
    (
        _mm256_add_epi32(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        ),
        _mm256_madd_epi16(bs, b.m),
    )
}

/// The sum of the parts of the first `n` vectors, the others being zero.
#[inline]
#[target_feature(enable = "avx2")]
fn reduce8(v: &[__m256i; 8], n: usize) -> __m256i {
    let h = |a, b| _mm256_hadd_epi32(a, b);
    let zero = _mm256_setzero_si256();
    let half = |v: __m256i| {
        _mm256_zextsi128_si256(_mm_add_epi32(
            _mm256_castsi256_si128(v),
            _mm256_extracti128_si256::<1>(v),
        ))
    };
    if n == 1 {
        let v = half(v[0]);
        return h(h(v, zero), zero);
    }
    if n <= 4 {
        return half(h(h(v[0], v[1]), h(v[2], v[3])));
    }
    let lo = h(h(v[0], v[1]), h(v[2], v[3]));
    let hi = h(h(v[4], v[5]), h(v[6], v[7]));
    _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(lo, hi),
        _mm256_permute2x128_si256::<0x31>(lo, hi),
    )
}

macro_rules! kernel {
    ($name:ident, $bytes:ident, $decode:ident, |$x:ident, $d:ident, $sum:ident, $off:ident| $value:expr) => {
        /// `out[t] = row · ys[t]`.
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
        pub(super) fn $name(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
            assert_eq!(ys.len(), out.len());
            for (ys, out) in ys.chunks(8).zip(out.chunks_mut(8)) {
                let mut acc = _mm256_setzero_ps();
                for (i, $x) in row.chunks_exact($bytes).enumerate() {
                    let b = $decode($x);
                    let mut s = [_mm256_setzero_si256(); 8];
                    let mut o = [_mm256_setzero_si256(); 8];
                    let mut d = [0f32; 8];
                    for (t, y) in ys.iter().enumerate() {
                        (s[t], o[t]) = sums(&b, &y[i]);
                        d[t] = y[i].d;
                    }
                    let ($sum, $off) = (reduce8(&s, ys.len()), reduce8(&o, ys.len()));
                    // SAFETY: `d` holds 8 f32.
                    let $d = unsafe { _mm256_loadu_ps(d.as_ptr()) };
                    acc = _mm256_add_ps(acc, $value);
                }
                let mut a = [0f32; 8];
                // SAFETY: `a` holds 8 f32.
                unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc) };
                out.copy_from_slice(&a[..out.len()]);
            }
        }
    };
}

/// `(scale · d) · sum − (min · d) · off`.
#[inline]
#[target_feature(enable = "avx2")]
fn with_mins(x: &[u8], d: __m256, sum: __m256i, off: __m256i) -> __m256 {
    let part = |at, v| {
        let k = _mm256_mul_ps(_mm256_set1_ps(scalar::f16(x, at)), d);
        _mm256_mul_ps(k, _mm256_cvtepi32_ps(v))
    };
    _mm256_sub_ps(part(0, sum), part(2, off))
}

kernel!(q4_k, B_Q4_K, decode_q4, |x, d, sum, off| with_mins(
    x, d, sum, off
));
kernel!(q5_k, B_Q5_K, decode_q5, |x, d, sum, off| with_mins(
    x, d, sum, off
));
kernel!(q6_k, B_Q6_K, decode_q6, |x, d, sum, off| {
    let v = _mm256_sub_epi32(sum, _mm256_slli_epi32::<5>(off));
    let k = _mm256_mul_ps(_mm256_set1_ps(scalar::f16(x, 208)), d);
    _mm256_mul_ps(k, _mm256_cvtepi32_ps(v))
});

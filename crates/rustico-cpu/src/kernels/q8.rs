//! Dot products of the Q8_0 and Q4_0 weight rows with Q8_0 activations ([`super::mxfp4::BlockQ8`]).
//!
//! Blocks of 32 values: an f16 scale and 32 `i8` (Q8_0), or 16 bytes of nibbles, value `i` in the
//! low half of byte `i` and value `i + 16` in the high one, stored plus 8 (Q4_0). Every
//! implementation sums a block exactly in integers over 8 lanes and adds `sum · scale` to 8 f32
//! lanes, so they are **bit-identical**.

use rustico_gguf::GgmlType;
use rustico_quant::f16_to_f32;

use super::mxfp4::{BlockQ8, Dot};

/// Bytes of a block.
const Q8_0: usize = 34;
const Q4_0: usize = 18;

/// The fastest dot product of `ty` on this CPU, for the types with Q8_0 activations.
pub fn dot_fn(ty: GgmlType) -> Option<Dot> {
    #[cfg(target_arch = "x86_64")]
    {
        if super::avx512::available() {
            match ty {
                // SAFETY: AVX-512 VL and VNNI checked by `available`.
                GgmlType::Q8_0 => return Some(|r, y| unsafe { x86::q8_0_vnni(r, y) }),
                // SAFETY: as above.
                GgmlType::Q4_0 => return Some(|r, y| unsafe { x86::q4_0_vnni(r, y) }),
                _ => {}
            }
        }
        if super::avx2::available() {
            match ty {
                // SAFETY: AVX2 checked by `available`.
                GgmlType::Q8_0 => return Some(|r, y| unsafe { x86::q8_0_avx2(r, y) }),
                // SAFETY: as above.
                GgmlType::Q4_0 => return Some(|r, y| unsafe { x86::q4_0_avx2(r, y) }),
                _ => {}
            }
        }
    }
    scalar_fn(ty)
}

/// The reference.
pub fn scalar_fn(ty: GgmlType) -> Option<Dot> {
    match ty {
        GgmlType::Q8_0 => Some(|r, y| scalar::<Q8_0>(r, y, |b, i| b[i] as i8)),
        GgmlType::Q4_0 => Some(|r, y| {
            scalar::<Q4_0>(r, y, |b, i| {
                let v = if i < 16 { b[i] & 15 } else { b[i - 16] >> 4 };
                v as i8 - 8
            })
        }),
        _ => None,
    }
}

fn scale(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn scalar<const B: usize>(row: &[u8], y: &[BlockQ8], value: fn(&[u8], usize) -> i8) -> f32 {
    assert_eq!(row.len(), y.len() * B);
    let mut acc = [0f32; 8];
    for (w, y) in row.chunks_exact(B).zip(y) {
        let s = scale(w) * y.d;
        for (l, a) in acc.iter_mut().enumerate() {
            let sum: i32 = (4 * l..4 * l + 4)
                .map(|i| value(&w[2..], i) as i32 * y.qs[i] as i32)
                .sum();
            *a += sum as f32 * s;
        }
    }
    acc.iter().sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    #[target_feature(enable = "avx2")]
    fn q8_values(b: &[u8]) -> __m256i {
        assert!(b.len() >= Q8_0);
        // SAFETY: 32 bytes at offset 2 of `b`, checked above.
        unsafe { _mm256_loadu_si256(b.as_ptr().add(2).cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn q4_values(b: &[u8]) -> __m256i {
        assert!(b.len() >= Q4_0);
        // SAFETY: 16 bytes at offset 2 of `b`, checked above.
        let v = unsafe { _mm_loadu_si128(b.as_ptr().add(2).cast()) };
        let v = _mm256_set_m128i(_mm_srli_epi16::<4>(v), v);
        _mm256_sub_epi8(
            _mm256_and_si256(v, _mm256_set1_epi8(15)),
            _mm256_set1_epi8(8),
        )
    }

    #[target_feature(enable = "avx2")]
    fn activations(y: &BlockQ8) -> __m256i {
        // SAFETY: `qs` is 32 bytes.
        unsafe { _mm256_loadu_si256(y.qs.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn sum(acc: __m256) -> f32 {
        let mut a = [0f32; 8];
        // SAFETY: `a` holds 8 f32.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc) };
        a.iter().sum()
    }

    /// `acc + s · Σ₄ w·q`, the activations (never −128) signed by the weights.
    macro_rules! kernels {
        ($bytes:ident, $values:ident, $avx2:ident, $vnni:ident) => {
            #[target_feature(enable = "avx2")]
            pub fn $avx2(row: &[u8], y: &[BlockQ8]) -> f32 {
                assert_eq!(row.len(), y.len() * $bytes);
                let mut acc = _mm256_setzero_ps();
                for (b, y) in row.chunks_exact($bytes).zip(y) {
                    let (w, q) = ($values(b), activations(y));
                    let p = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(w, q));
                    let p = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
                    let s = _mm256_set1_ps(scale(b) * y.d);
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(p), s));
                }
                sum(acc)
            }

            #[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
            pub fn $vnni(row: &[u8], y: &[BlockQ8]) -> f32 {
                assert_eq!(row.len(), y.len() * $bytes);
                let mut acc = _mm256_setzero_ps();
                for (b, y) in row.chunks_exact($bytes).zip(y) {
                    let (w, q) = ($values(b), activations(y));
                    let p = _mm256_dpbusd_epi32(
                        _mm256_setzero_si256(),
                        _mm256_abs_epi8(q),
                        _mm256_sign_epi8(w, q),
                    );
                    let s = _mm256_set1_ps(scale(b) * y.d);
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(p), s));
                }
                sum(acc)
            }
        };
    }
    kernels!(Q8_0, q8_values, q8_0_avx2, q8_0_vnni);
    kernels!(Q4_0, q4_values, q4_0_avx2, q4_0_vnni);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::mxfp4::{BLOCK, quantize_q8};

    #[test]
    fn every_implementation_equals_the_scalar_and_the_dequantized_product() {
        let mut s = 7u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let n = 512;
        let x: Vec<f32> = (0..n)
            .map(|_| (next() % 2001) as f32 / 500.0 - 2.0)
            .collect();
        let mut y = vec![BlockQ8::default(); n / BLOCK];
        quantize_q8(&x, &mut y);
        for (ty, bytes) in [(GgmlType::Q8_0, Q8_0), (GgmlType::Q4_0, Q4_0)] {
            for round in 0..50 {
                let mut row = Vec::new();
                for _ in 0..n / BLOCK {
                    row.extend((0x2c00u16 + (next() % 1024) as u16).to_le_bytes());
                    // -128 never comes out of a quantizer
                    row.extend((2..bytes).map(|_| match next() as u8 {
                        0x80 if ty == GgmlType::Q8_0 => 0x81,
                        b => b,
                    }));
                }
                let want = scalar_fn(ty).unwrap()(&row, &y);
                assert_eq!(dot_fn(ty).unwrap()(&row, &y).to_bits(), want.to_bits());
                #[cfg(target_arch = "x86_64")]
                if crate::kernels::avx2::available() {
                    // SAFETY: AVX2 checked above.
                    let got = unsafe {
                        match ty {
                            GgmlType::Q8_0 => x86::q8_0_avx2(&row, &y),
                            _ => x86::q4_0_avx2(&row, &y),
                        }
                    };
                    assert_eq!(got.to_bits(), want.to_bits(), "avx2 {ty:?} {round}");
                }
                let mut w = vec![0f32; n];
                rustico_quant::dequantize(ty, &row, &mut w).unwrap();
                let exact: f64 = w
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| {
                        let y = &y[i / BLOCK];
                        w as f64 * (y.qs[i % BLOCK] as f32 * y.d) as f64
                    })
                    .sum();
                let size: f32 = w.iter().map(|w| w.abs()).sum();
                assert!((want as f64 - exact).abs() < 1e-5 * size as f64, "{ty:?}");
            }
        }
    }
}

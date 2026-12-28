//! Emulation of the activation rounding of ggml's CPU matmuls, for comparing with llama.cpp.
//!
//! ggml does not multiply a quantized weight by the f32 activation: it first converts the
//! activation to the weight's `vec_dot_type` (Q8_0 for Q8_0 weights, Q8_K for the K and IQ
//! types, bf16 for BF16, f16 for F16). The reference computes in exact f32 by default; with
//! [`set_enabled`] the current thread's [`super::Matrix::matvec`] (and the BF16 conv of the
//! Engram) round their input the same way first. Sources: `quantize_row_q8_0` (x86 AVX path:
//! scale `127/amax`, round half to even), `quantize_row_q8_K_ref`, `GGML_FP32_TO_BF16`.

use std::cell::Cell;

use rustico_gguf::GgmlType;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
}

/// Turns the emulation on or off for the calling thread.
pub fn set_enabled(on: bool) {
    ENABLED.with(|e| e.set(on));
}

pub fn enabled() -> bool {
    ENABLED.with(|e| e.get())
}

/// What ggml feeds a dot product with a `ty` weight, or `None` if `x` is used as is (F32).
pub fn for_weight(ty: GgmlType, x: &[f32]) -> Option<Vec<f32>> {
    use GgmlType::*;
    match ty {
        F32 | F64 | I8 | I16 | I32 | I64 => None,
        F16 => Some(x.iter().map(|&v| f16_round(v)).collect()),
        BF16 => Some(bf16(x)),
        // vec_dot_type Q8_0 (Q8_1 for Q4_1/Q5_1: the same quantized values plus a sum)
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | IQ4_NL | MXFP4 => Some(q8_0(x)),
        _ => Some(q8_k(x)),
    }
}

/// f32 → f16 → f32 with round-to-nearest-even, subnormals and overflow to infinity.
pub fn f16_round(x: f32) -> f32 {
    rustico_quant::f16_to_f32(f32_to_f16(x))
}

/// f32 → f16 bits, round to nearest even (subnormals, overflow to infinity), as ggml stores scales.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // subnormal (or zero): shift the full mantissa, round to nearest even
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut h = m >> shift;
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1; // a carry into the exponent is the correct rounding
    }
    sign | h as u16
}

pub fn bf16(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let u = v.to_bits();
            if v.is_nan() {
                return f32::from_bits((u | 0x0040_0000) & 0xffff_0000);
            }
            f32::from_bits(((u + (0x7fff + ((u >> 16) & 1))) >> 16) << 16)
        })
        .collect()
}

/// Q8_0 blocks of 32: f16 scale `amax/127`, values `round_even(x · 127/amax)`.
pub fn q8_0(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = f16_round(amax / 127.0);
        // a scale that rounds to zero zeroes the block: ggml multiplies integers by it, while
        // here `127 / amax` can overflow and turn a zero value into NaN
        if d == 0.0 {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let id = 127.0 / amax;
        out.extend(b.iter().map(|&v| (v * id).round_ties_even() * d));
    }
    out
}

/// Q8_K blocks of 256: f32 scale with the sign of the largest value, `-127/max`.
pub fn q8_k(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(256) {
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in b {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let iscale = -127.0 / max;
        // as in `q8_0`: the scale of a block of tiny values is zero
        if !iscale.is_finite() {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let d = 1.0 / iscale;
        // nearest_int in ggml rounds half to even (magic-number trick).
        out.extend(
            b.iter()
                .map(|&v| (iscale * v).round_ties_even().min(127.0) * d),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_rounding_matches_exhaustive_neighbours() {
        // every f16 value maps to itself; midpoints round to even
        for h in 0u16..0x7c00 {
            let v = rustico_quant::f16_to_f32(h);
            assert_eq!(f32_to_f16(v), h, "{h:#x}");
            assert_eq!(f32_to_f16(-v), h | 0x8000);
            let next = rustico_quant::f16_to_f32(h + 1);
            let mid = ((v as f64 + next as f64) / 2.0) as f32;
            if (mid as f64) == (v as f64 + next as f64) / 2.0 {
                let even = if h & 1 == 0 { h } else { h + 1 };
                assert_eq!(f32_to_f16(mid), even, "mid {h:#x}");
            }
        }
        assert_eq!(f32_to_f16(1e6), 0x7c00);
    }

    #[test]
    fn q8_blocks_of_tiny_values_are_zero() {
        // squared ReLU leaves subnormals next to zeros
        let mut x = vec![0.0f32; 256];
        x[1] = 1e-44;
        for y in [q8_0(&x), q8_k(&x)] {
            assert_eq!(y, vec![0.0; 256]);
        }
    }

    #[test]
    fn q8_blocks_are_exact_on_grid() {
        let x: Vec<f32> = (0..256)
            .map(|i| ((i % 255) as f32 - 127.0) / 127.0)
            .collect();
        for (a, b) in q8_k(&x).iter().zip(&x) {
            assert!((a - b).abs() < 1e-6);
        }
        // a value between grid points moves to the nearest one
        let y = q8_0(&[1.0, 0.5 / 127.0 + 1e-4]);
        assert!((y[1] - 1.0 / 127.0).abs() < 1e-3);
        assert_eq!(bf16(&[1.0 + 1e-3])[0], 1.0);
    }
}

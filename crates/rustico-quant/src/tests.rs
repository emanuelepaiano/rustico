use super::*;

#[test]
fn f16_known_values() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert!(f16_to_f32(0x8000).is_sign_negative());
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
    assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24)); // largest subnormal
    assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14)); // smallest normal
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
}

#[test]
fn f16_every_value_matches_formula() {
    for h in 0..=u16::MAX {
        let v = f16_to_f32(h);
        let (s, e, m) = (
            (h >> 15) as i32,
            ((h >> 10) & 0x1f) as i32,
            (h & 0x3ff) as f64,
        );
        let expect = match e {
            0 => m * 2f64.powi(-24),
            31 => {
                if m == 0.0 {
                    f64::INFINITY
                } else {
                    assert!(v.is_nan());
                    continue;
                }
            }
            _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
        };
        let expect = if s == 1 { -expect } else { expect } as f32;
        assert_eq!(v.to_bits(), expect.to_bits(), "h = {h:#06x}");
    }
}

#[test]
fn bf16() {
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xc040), -3.0);
}

#[test]
fn q8_0_block() {
    let mut b = vec![0u8; 34];
    b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    for j in 0..32 {
        b[2 + j] = (j as i8 - 16) as u8;
    }
    let mut y = vec![0.0; 32];
    dequantize(GgmlType::Q8_0, &b, &mut y).unwrap();
    for (j, v) in y.iter().enumerate() {
        assert_eq!(*v, (j as f32 - 16.0) * 0.5);
    }
}

#[test]
fn iq4_nl_block() {
    let mut b = vec![0u8; 18];
    b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
    b[2] = 0xf0; // low nibble 0, high nibble 15
    let mut y = vec![0.0; 32];
    dequantize(GgmlType::IQ4_NL, &b, &mut y).unwrap();
    assert_eq!(y[0], -127.0);
    assert_eq!(y[16], 113.0);
}

#[test]
fn errors() {
    let mut y = vec![0.0; 32];
    assert!(matches!(
        dequantize(GgmlType::Q8_0, &[0; 33], &mut y),
        Err(QuantError::SizeMismatch { .. })
    ));
    let mut y = vec![0.0; 256];
    assert_eq!(
        dequantize(GgmlType::TQ1_0, &[0; 54], &mut y),
        Err(QuantError::Unsupported(GgmlType::TQ1_0))
    );
    assert!(is_supported(GgmlType::IQ1_M));
    assert!(!is_supported(GgmlType::Q3_K));
}

/// Compares the quantizers with ggml's own output (`ggml_quantize_chunk`, no imatrix) for the
/// data in the folder `RUSTICO_QUANT_REF`: `input.f32` (64 rows × 1024) and `ref_<ggml type id>.bin`.
/// The folder is made by a short script that calls `libggml-base.so` (see docs/bench).
#[test]
#[ignore = "needs RUSTICO_QUANT_REF"]
fn quantizers_match_ggml() {
    let dir = std::env::var("RUSTICO_QUANT_REF").expect("RUSTICO_QUANT_REF");
    let raw = std::fs::read(format!("{dir}/input.f32")).unwrap();
    let x: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for (ty, id) in [
        (GgmlType::Q8_0, 8),
        (GgmlType::Q4_K, 12),
        (GgmlType::Q5_K, 13),
        (GgmlType::Q6_K, 14),
    ] {
        let want = std::fs::read(format!("{dir}/ref_{id}.bin")).unwrap();
        let got = encode::quantize(ty, &x).unwrap();
        assert_eq!(got.len(), want.len(), "{ty}: size");
        let bs = ty
            .row_bytes(if ty == GgmlType::Q8_0 { 32 } else { 256 })
            .unwrap() as usize;
        let bad: Vec<usize> = got
            .chunks(bs)
            .zip(want.chunks(bs))
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        assert!(
            bad.is_empty(),
            "{ty}: {} of {} blocks differ from ggml (first: {:?})",
            bad.len(),
            got.len() / bs,
            &bad[..bad.len().min(8)]
        );
    }
}

#[test]
fn quantize_then_dequantize_is_close() {
    let x: Vec<f32> = (0..2048)
        .map(|i| ((i as f32 * 0.37).sin() + (i as f32 * 0.011).cos()) * 0.05)
        .collect();
    for (ty, tol) in [
        (GgmlType::Q8_0, 0.008),
        (GgmlType::Q6_K, 0.02),
        (GgmlType::Q5_K, 0.04),
        (GgmlType::Q4_K, 0.09),
        (GgmlType::Q4_0, 0.14),
    ] {
        let q = encode::quantize(ty, &x).unwrap();
        let mut y = vec![0f32; x.len()];
        dequantize(ty, &q, &mut y).unwrap();
        let rms =
            (x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / x.len() as f32).sqrt();
        let ref_rms = (x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32).sqrt();
        assert!(rms / ref_rms < tol, "{ty}: relative rmse {}", rms / ref_rms);
    }
}

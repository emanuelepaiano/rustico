//! The generic matvec of the SYCL library against `rustico_quant::dequantize` + f64, for every
//! type. With the host stub (no oneAPI, `is_stub()`) this checks the FFI layer and the decoding
//! logic shared with the SYCL kernels (`cpp/dequant.h`), not the SYCL code itself.
use rustico_gguf::GgmlType as G;
use rustico_sycl::{QuantType as Q, SyclDevice, is_stub};
use rustico_vulkan::testutil::{Rng, random_weights};

fn cases() -> Vec<(&'static str, Q, G)> {
    vec![
        ("f32", Q::F32, G::F32),
        ("bf16", Q::Bf16, G::BF16),
        ("q8_0", Q::Q8_0, G::Q8_0),
        ("q4_k", Q::Q4K, G::Q4_K),
        ("q5_k", Q::Q5K, G::Q5_K),
        ("q6_k", Q::Q6K, G::Q6_K),
        ("iq4_xs", Q::Iq4Xs, G::IQ4_XS),
        ("iq2_xxs", Q::Iq2Xxs, G::IQ2_XXS),
        ("iq2_xs", Q::Iq2Xs, G::IQ2_XS),
        ("iq2_s", Q::Iq2S, G::IQ2_S),
        ("iq3_xxs", Q::Iq3Xxs, G::IQ3_XXS),
        ("iq3_s", Q::Iq3S, G::IQ3_S),
        ("iq1_s", Q::Iq1S, G::IQ1_S),
        ("iq1_m", Q::Iq1M, G::IQ1_M),
    ]
}

#[test]
fn matvec_matches_the_reference_for_every_type() {
    let dev = SyclDevice::new(0).expect("device 0");
    println!("stub: {}", is_stub());
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (name, q, g) in cases() {
        let unit = q.block().1.max(32);
        for (rows, cols, tokens) in [(1usize, unit, 1usize), (7, unit * 2, 3), (65, unit * 9, 2)] {
            let (w, _, _) = random_weights(name, rows, cols, &mut rng);
            let mut deq = vec![0f32; rows * cols];
            rustico_quant::dequantize(g, &w, &mut deq).unwrap();
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
            let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (bw, bx, by) = (
                dev.alloc(w.len() + 8).unwrap(),
                dev.alloc(xb.len()).unwrap(),
                dev.alloc(4 * tokens * rows).unwrap(),
            );
            bw.write(&w).unwrap();
            bx.write(&xb).unwrap();
            dev.matvec(q, &bw, &bx, &by, rows, cols, tokens, Some(&tabs))
                .unwrap();
            dev.wait().unwrap();
            let mut out = vec![0u8; 4 * tokens * rows];
            by.read(&mut out).unwrap();
            let got: Vec<f32> = out
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (mut worst, mut scale) = (0f64, 1e-9f64);
            for t in 0..tokens {
                for r in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|c| deq[r * cols + c] as f64 * x[t * cols + c] as f64)
                        .sum();
                    worst = worst.max((got[t * rows + r] as f64 - want).abs());
                    scale = scale.max(want.abs());
                }
            }
            println!(
                "{name} {rows}x{cols}x{tokens}: max relative error {:.2e}",
                worst / scale
            );
            assert!(worst / scale < 1e-4, "{name}: {}", worst / scale);
        }
    }
}

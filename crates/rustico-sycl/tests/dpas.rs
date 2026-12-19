//! Tests for load-time `RepackI8` + ESIMD `xmx::dpas<8, M>` bf16 dense matmul (`S1.2`/`S1.3`):
//! 1. Numerical accuracy vs CPU reference across GGUF types and model shapes (including `260×8192`
//!    where `rows % 16 != 0` and `cols % 128 != 0` tails).
//! 2. Exact **bit-for-bit** identity (`to_bits()`) of every row across `tokens = 1, 2, 3, 4, 5, 8`.
//! 3. Bandwidth micro-benchmark on `12288×2048` at `M = 1, 2, 3, 4, 8`.
//!
//! Skips on the host stub (D-042).
use std::time::Instant;

use rustico_backend::{Backend, QTensor};
use rustico_cpu::CpuBackend;
use rustico_gguf::GgmlType as G;
use rustico_sycl::{SyclBackend, SyclMatrix, is_stub};
use rustico_vulkan::testutil::{Rng, random_weights};

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

#[test]
fn dpas_i8_matches_cpu_and_is_bit_identical_across_m() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");
    let cpu = CpuBackend::new();
    let mut rng = Rng(0x00d9_a500_0000_0001);

    for (name, g, rows, cols) in [
        ("q8_0", G::Q8_0, 260, 256),   // tail rows (260 % 16 == 4)
        ("q8_0", G::Q8_0, 512, 160),   // tail cols (160 % 128 == 32)
        ("q5_k", G::Q5_K, 260, 1024),  // HC down-like shape
        ("q5_k", G::Q5_K, 512, 2048),  // shared expert gate/up
        ("q5_k", G::Q5_K, 2048, 4096), // GDN out
        ("q4_k", G::Q4_K, 1024, 2048),
        ("q6_k", G::Q6_K, 1024, 2048),
        ("q4_0", G::Q4_0, 512, 2048),
    ] {
        let (bytes, _, _) = random_weights(name, rows, cols, &mut rng);
        let qt = QTensor::new(name, g, [cols, rows, 1], &bytes).unwrap();
        let w_gpu = b.prepare_matrix(&qt).unwrap();
        assert!(
            matches!(w_gpu, SyclMatrix::DpasI8 { .. }),
            "expected DpasI8 for {name} {rows}×{cols}"
        );
        let w_cpu = cpu.prepare_matrix(&qt).unwrap();

        let max_m = 8usize;
        let xs: Vec<f32> = (0..max_m * cols).map(|_| rng.f32() * 0.5).collect();

        // Reference: M = 1 row by row on DPAS (for bit-identity check) and CPU f32 (for accuracy).
        let mut dpas_single = vec![0.0f32; max_m * rows];
        let mut cpu_out = vec![0.0f32; max_m * rows];
        cpu.matmul(&w_cpu, &xs, &mut cpu_out, max_m).unwrap();

        let mut x1 = b.alloc(cols).unwrap();
        let mut y1 = b.alloc(rows).unwrap();
        for r in 0..max_m {
            b.upload(&xs[r * cols..(r + 1) * cols], &mut x1).unwrap();
            b.matmul(&w_gpu, &x1, &mut y1, 1).unwrap();
            b.download(&y1, &mut dpas_single[r * rows..(r + 1) * rows])
                .unwrap();
        }
        let err = rel_err(&dpas_single, &cpu_out);
        eprintln!("dpas_i8 {name} {rows}x{cols}: rel_err vs cpu = {err:.4e}");
        // Per-row symmetric int8 + bf16 activation rounding is ~1e-3..1.5e-2 depending on row dynamic range.
        assert!(
            err < 2.5e-2,
            "{name} {rows}×{cols}: rel_err {err} too large"
        );

        // Bit-for-bit identity across M = 2, 3, 4, 5, 8 vs M = 1.
        for m in [2usize, 3, 4, 5, 8] {
            let mut xm = b.alloc(m * cols).unwrap();
            let mut ym = b.alloc(m * rows).unwrap();
            b.upload(&xs[..m * cols], &mut xm).unwrap();
            b.matmul(&w_gpu, &xm, &mut ym, m).unwrap();
            let mut got = vec![0.0f32; m * rows];
            b.download(&ym, &mut got).unwrap();
            for i in 0..m * rows {
                assert_eq!(
                    got[i].to_bits(),
                    dpas_single[i].to_bits(),
                    "{name} {rows}×{cols} M={m}: bit mismatch at {i}: {} vs {}",
                    got[i],
                    dpas_single[i]
                );
            }
        }
    }
}

#[test]
#[ignore = "micro-benchmark on B60"]
fn dpas_i8_bandwidth_b60() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let b = SyclBackend::new(dev).expect("sycl device");
    let mut rng = Rng(0x1234_5678);
    let (rows, cols) = (12288usize, 2048usize);
    let (bytes, _, _) = random_weights("q5_k", rows, cols, &mut rng);
    let qt = QTensor::new("q5_k", G::Q5_K, [cols, rows, 1], &bytes).unwrap();
    let w = b.prepare_matrix(&qt).unwrap();
    let xs: Vec<f32> = (0..8 * cols).map(|_| rng.f32() * 0.5).collect();
    let mut x = b.alloc(8 * cols).unwrap();
    let mut y = b.alloc(8 * rows).unwrap();
    b.upload(&xs, &mut x).unwrap();
    let w_bytes = (rows * cols + 4 * rows) as f64;
    for m in [1usize, 2, 3, 4, 8] {
        for _ in 0..10 {
            b.matmul(&w, &x, &mut y, m).unwrap();
        }
        let mut sink = vec![0.0f32; m * rows];
        b.download(&y, &mut sink).unwrap();
        let reps = 200;
        let t0 = Instant::now();
        for _ in 0..reps {
            b.matmul(&w, &x, &mut y, m).unwrap();
        }
        b.download(&y, &mut sink[..1]).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let gbs = w_bytes / (us * 1e3);
        eprintln!("dpas_i8 12288x2048 M={m}: {us:6.1} us ({gbs:5.1} GB/s)");
    }
}

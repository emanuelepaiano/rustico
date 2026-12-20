//! Tests for S1.4 fused MoE ESIMD `xmx::dpas<8, M>` (`cpp/moe_dpas.cpp`):
//! 1. Numerical accuracy vs `CpuBackend::moe_ffn` for both `W4G128` (AutoRound-style shared scale
//!    across 4 Q4_0 blocks) and `W4G32` (arbitrary per-32 Q4_0 scales), with fused shared expert.
//! 2. Exact **bit-for-bit** identity (`to_bits()`) of every token across `n = 1, 2, 3, 4, 8`.
//! 3. Full Qwen4-shape micro-benchmark (`256 experts, top-8, H=2048, I=512, SI=512`) on B60.
//!
//! Skips on the host stub (D-042).
use std::time::Instant;

use rustico_backend::blocks::{MoeDims, MoeViews, SharedExpertViews};
use rustico_backend::{Backend, QTensor};
use rustico_cpu::CpuBackend;
use rustico_gguf::GgmlType as G;
use rustico_sycl::{SyclBackend, is_stub};
use rustico_vulkan::testutil::{Rng, random_weights};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Forces every 4 consecutive Q4_0 blocks of 32 (one 128-K group) to share the first block's fp16
/// scale so `is_q4_0_g128` selects the lossless `W4G128` path (exact AutoRound Q4_0 structure).
fn make_g128_q4_0(bytes: &mut [u8], rows: usize, cols: usize) {
    let nb_row = cols / 32;
    let groups = cols / 128;
    for r in 0..rows {
        let row = &mut bytes[r * nb_row * 18..];
        for g in 0..groups {
            let b0 = g * 4 * 18;
            let d0 = [row[b0], row[b0 + 1]];
            for s in 1..4 {
                let bs = (g * 4 + s) * 18;
                row[bs] = d0[0];
                row[bs + 1] = d0[1];
            }
        }
    }
}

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
fn moe_dpas_matches_cpu_and_is_bit_identical_across_n() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");
    let cpu = CpuBackend::new();

    for force_g128 in [true, false] {
        let mut rng = Rng(if force_g128 {
            0x0012_8000_0001
        } else {
            0x0032_0000_0002
        });
        let (h, inter, si, ne_x, nu) = (2048usize, 512usize, 512usize, 256usize, 8usize);
        let d = MoeDims {
            n_expert: ne_x,
            n_used: nu,
        };
        let router_v: Vec<f32> = (0..ne_x * h).map(|_| rng.f32() * 0.5).collect();
        let router_b = f32_bytes(&router_v);
        let (mut gate_b, _, _) = random_weights("q4_0", ne_x * inter, h, &mut rng);
        let (mut up_b, _, _) = random_weights("q4_0", ne_x * inter, h, &mut rng);
        let (mut dn_b, _, _) = random_weights("q4_0", ne_x * h, inter, &mut rng);
        if force_g128 {
            make_g128_q4_0(&mut gate_b, ne_x * inter, h);
            make_g128_q4_0(&mut up_b, ne_x * inter, h);
            make_g128_q4_0(&mut dn_b, ne_x * h, inter);
        }
        let (sh_gate_b, _, _) = random_weights("q5_k", si, h, &mut rng);
        let (sh_up_b, _, _) = random_weights("q5_k", si, h, &mut rng);
        let (sh_dn_b, _, _) = random_weights("q5_k", h, si, &mut rng);
        let sh_gi_v: Vec<f32> = (0..h).map(|_| rng.f32() * 0.5).collect();
        let sh_gi_b = f32_bytes(&sh_gi_v);

        let views = MoeViews {
            router: QTensor::new("router", G::F32, [h, ne_x, 1], &router_b).unwrap(),
            gate: QTensor::new("gate", G::Q4_0, [h, inter, ne_x], &gate_b).unwrap(),
            up: QTensor::new("up", G::Q4_0, [h, inter, ne_x], &up_b).unwrap(),
            down: QTensor::new("down", G::Q4_0, [inter, h, ne_x], &dn_b).unwrap(),
            shared: Some(SharedExpertViews {
                gate: QTensor::new("sh_gate", G::Q5_K, [h, si, 1], &sh_gate_b).unwrap(),
                up: QTensor::new("sh_up", G::Q5_K, [h, si, 1], &sh_up_b).unwrap(),
                down: QTensor::new("sh_dn", G::Q5_K, [si, h, 1], &sh_dn_b).unwrap(),
                gate_inp: QTensor::new("sh_gi", G::F32, [h, 1, 1], &sh_gi_b).unwrap(),
            }),
        };

        let w_gpu = b.prepare_moe(&d, &views).unwrap();
        let w_cpu = cpu.prepare_moe(&d, &views).unwrap();

        let max_n = 10usize;
        // Make rows correlated (like real consecutive tokens) so routed experts hit pk.n = 2, 3, 4, 8!
        let base_x: Vec<f32> = (0..h).map(|_| rng.f32() * 10.0).collect();
        let mut xs = vec![0.0f32; max_n * h];
        for r in 0..max_n {
            for c in 0..h {
                xs[r * h + c] = base_x[c] + rng.f32() * (r as f32) * 0.5;
            }
        }
        let mut cpu_out = vec![0.0f32; max_n * h];
        cpu.moe_ffn(&d, &w_cpu, &xs, &mut cpu_out, max_n).unwrap();

        let mut single = vec![0.0f32; max_n * h];
        let mut x1 = b.alloc(h).unwrap();
        let mut y1 = b.alloc(h).unwrap();
        for r in 0..max_n {
            b.upload(&xs[r * h..(r + 1) * h], &mut x1).unwrap();
            b.moe_ffn(&d, &w_gpu, &x1, &mut y1, 1).unwrap();
            b.download(&y1, &mut single[r * h..(r + 1) * h]).unwrap();
        }
        let err = rel_err(&single, &cpu_out);
        eprintln!(
            "moe_dpas ({}): rel_err vs cpu = {err:.4e}",
            if force_g128 { "W4G128" } else { "W4G32" }
        );
        assert!(err < 3.0e-2, "moe_dpas rel_err {err} too large");

        // Bit-for-bit identity across n = 2, 3, 4, 8, 10 vs n = 1!
        for n in [2usize, 3, 4, 8, 10] {
            let mut xn = b.alloc(n * h).unwrap();
            let mut yn = b.alloc(n * h).unwrap();
            b.upload(&xs[..n * h], &mut xn).unwrap();
            b.moe_ffn(&d, &w_gpu, &xn, &mut yn, n).unwrap();
            let mut got = vec![0.0f32; n * h];
            b.download(&yn, &mut got).unwrap();
            for i in 0..n * h {
                assert_eq!(
                    got[i].to_bits(),
                    single[i].to_bits(),
                    "g128={force_g128} n={n}: bit mismatch at {i}: {} vs {}",
                    got[i],
                    single[i]
                );
            }
        }
    }
}

#[test]
#[ignore = "micro-benchmark on B60"]
fn moe_dpas_qwen4_layer_bench_b60() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");
    let mut rng = Rng(0x2026_1219);
    let (h, inter, si, ne_x, nu) = (2048usize, 512usize, 512usize, 256usize, 8usize);
    let d = MoeDims {
        n_expert: ne_x,
        n_used: nu,
    };
    let router_v: Vec<f32> = (0..ne_x * h).map(|_| rng.f32() * 0.2).collect();
    let router_b = f32_bytes(&router_v);
    let (mut gate_b, _, _) = random_weights("q4_0", ne_x * inter, h, &mut rng);
    let (mut up_b, _, _) = random_weights("q4_0", ne_x * inter, h, &mut rng);
    let (mut dn_b, _, _) = random_weights("q4_0", ne_x * h, inter, &mut rng);
    make_g128_q4_0(&mut gate_b, ne_x * inter, h);
    make_g128_q4_0(&mut up_b, ne_x * inter, h);
    make_g128_q4_0(&mut dn_b, ne_x * h, inter);
    let (sh_gate_b, _, _) = random_weights("q5_k", si, h, &mut rng);
    let (sh_up_b, _, _) = random_weights("q5_k", si, h, &mut rng);
    let (sh_dn_b, _, _) = random_weights("q5_k", h, si, &mut rng);
    let sh_gi_v: Vec<f32> = (0..h).map(|_| rng.f32() * 0.2).collect();
    let sh_gi_b = f32_bytes(&sh_gi_v);
    let views = MoeViews {
        router: QTensor::new("router", G::F32, [h, ne_x, 1], &router_b).unwrap(),
        gate: QTensor::new("gate", G::Q4_0, [h, inter, ne_x], &gate_b).unwrap(),
        up: QTensor::new("up", G::Q4_0, [h, inter, ne_x], &up_b).unwrap(),
        down: QTensor::new("down", G::Q4_0, [inter, h, ne_x], &dn_b).unwrap(),
        shared: Some(SharedExpertViews {
            gate: QTensor::new("sh_gate", G::Q5_K, [h, si, 1], &sh_gate_b).unwrap(),
            up: QTensor::new("sh_up", G::Q5_K, [h, si, 1], &sh_up_b).unwrap(),
            down: QTensor::new("sh_dn", G::Q5_K, [si, h, 1], &sh_dn_b).unwrap(),
            gate_inp: QTensor::new("sh_gi", G::F32, [h, 1, 1], &sh_gi_b).unwrap(),
        }),
    };
    let w = b.prepare_moe(&d, &views).unwrap();
    let xs: Vec<f32> = (0..8 * h).map(|_| rng.f32() * 0.4).collect();
    let mut x = b.alloc(8 * h).unwrap();
    let mut y = b.alloc(8 * h).unwrap();
    b.upload(&xs, &mut x).unwrap();
    let mut sink = [0.0f32; 1];
    for n in [1usize, 2, 3, 4, 8] {
        for _ in 0..10 {
            b.moe_ffn(&d, &w, &x, &mut y, n).unwrap();
        }
        b.download(&y, &mut sink).unwrap();
        let reps = 100;
        let t0 = Instant::now();
        for _ in 0..reps {
            b.moe_ffn(&d, &w, &x, &mut y, n).unwrap();
        }
        b.download(&y, &mut sink).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!(
            "moe_dpas Qwen4 1-layer n={n}: {us:6.1} us/layer ({:5.2} ms for 40 layers)",
            us * 40.0 / 1000.0
        );
    }
}

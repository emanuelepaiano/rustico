//! Tests for S2.4 two-stage `lm_head` (W4G128 ESIMD shortlist + exact original-weight rescore):
//! 1. Top-1 argmax matches full `CpuBackend::matmul` (`Q6_K`) across random rows.
//! 2. Exact bit-for-bit identity of `(id, val.to_bits())` across `rows = 1, 2, 3, 4, 8`.
//! 3. Micro-benchmark at full Qwen4 vocab size (`248,320 × 2,048` `Q6_K`) on B60.
//!
//! Skips on the host stub (D-042).
use std::time::Instant;

use rustico_backend::{Backend, QTensor};
use rustico_cpu::CpuBackend;
use rustico_gguf::GgmlType as G;
use rustico_sycl::{SyclBackend, is_stub};
use rustico_vulkan::testutil::{Rng, random_weights};

#[test]
fn lm_head_2stage_matches_cpu_top1_and_is_bit_identical_across_m() {
    if is_stub() {
        return;
    }
    // Lower the threshold so this fast test exercises `LmHead2Stage` on 4096 rows (~16 MB).
    // SAFETY: single-threaded test process setup before backend matrix preparation.
    unsafe {
        std::env::set_var("RUSTICO_SYCL_LM2STAGE_MIN_ROWS", "2048");
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");
    let cpu = CpuBackend::new();

    let (vocab, h) = (4096usize, 2048usize);
    let mut rng = Rng(0x2026_5240);
    let (w_bytes, _, _) = random_weights("q6_k", vocab, h, &mut rng);
    let view = QTensor::new("output", G::Q6_K, [h, vocab, 1], &w_bytes).unwrap();
    let w_gpu = b.prepare_matrix(&view).unwrap();
    let w_cpu = cpu.prepare_matrix(&view).unwrap();

    let max_m = 8usize;
    let xs: Vec<f32> = (0..max_m * h).map(|_| rng.f32() * 0.6).collect();
    let mut cpu_logits = vec![0.0f32; max_m * vocab];
    cpu.matmul(&w_cpu, &xs, &mut cpu_logits, max_m).unwrap();
    let cpu_top1: Vec<(u32, f32)> = (0..max_m)
        .map(|r| {
            let row = &cpu_logits[r * vocab..(r + 1) * vocab];
            let (id, val) =
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                        if v > a.1 { (i, v) } else { a }
                    });
            (id as u32, val)
        })
        .collect();

    // M = 1 per row
    let mut single = vec![(0u32, 0.0f32); max_m];
    let mut x1 = b.alloc(h).unwrap();
    let mut dummy_logits = b.alloc(16).unwrap();
    for r in 0..max_m {
        b.upload(&xs[r * h..(r + 1) * h], &mut x1).unwrap();
        let mut out = [Vec::new()];
        b.matmul_argmax(&w_gpu, &x1, &mut dummy_logits, 1, vocab, &mut out)
            .unwrap();
        single[r] = out[0][0];
        assert_eq!(
            single[r].0, cpu_top1[r].0,
            "row {r}: 2-stage top-1 {} != cpu top-1 {} (val {} vs {})",
            single[r].0, cpu_top1[r].0, single[r].1, cpu_top1[r].1
        );
        let rel = (single[r].1 - cpu_top1[r].1).abs() / cpu_top1[r].1.abs().max(1e-6);
        assert!(rel < 1e-4, "row {r}: rescored logit mismatch rel={rel}");
    }

    // Exact bit-identity across M = 2, 3, 4, 8 vs M = 1!
    for m in [2usize, 3, 4, 8] {
        let mut xm = b.alloc(m * h).unwrap();
        b.upload(&xs[..m * h], &mut xm).unwrap();
        let mut out = vec![Vec::new(); m];
        b.matmul_argmax(&w_gpu, &xm, &mut dummy_logits, m, vocab, &mut out)
            .unwrap();
        for r in 0..m {
            assert_eq!(out[r][0].0, single[r].0, "m={m} row={r}: id mismatch");
            assert_eq!(
                out[r][0].1.to_bits(),
                single[r].1.to_bits(),
                "m={m} row={r}: val bit mismatch ({} vs {})",
                out[r][0].1,
                single[r].1
            );
        }
    }

    // Two-stage `matmul_top_k(k = 40)` matches CPU top-40 exact logits and is bit-identical across M = 1, 4.
    let k = 40usize;
    let mut xm4 = b.alloc(4 * h).unwrap();
    b.upload(&xs[..4 * h], &mut xm4).unwrap();
    let mut top4 = vec![Vec::new(); 4];
    b.matmul_top_k(&w_gpu, &xm4, &mut dummy_logits, 4, vocab, k, &mut top4)
        .unwrap();
    for r in 0..4 {
        assert_eq!(top4[r].len(), k);
        assert_eq!(top4[r][0].0, single[r].0);
        // Verify exact rescored logits against CPU for every returned candidate.
        let row_ref = &cpu_logits[r * vocab..(r + 1) * vocab];
        for &(id, val) in &top4[r] {
            let ref_v = row_ref[id as usize];
            let rel = (val - ref_v).abs() / ref_v.abs().max(1e-6);
            assert!(rel < 1e-4, "top_k row={r} id={id}: {val} vs {ref_v}");
        }
        // Check bit-identity against M = 1 `matmul_top_k`.
        b.upload(&xs[r * h..(r + 1) * h], &mut x1).unwrap();
        let mut top1 = [Vec::new()];
        b.matmul_top_k(&w_gpu, &x1, &mut dummy_logits, 1, vocab, k, &mut top1)
            .unwrap();
        assert_eq!(top4[r].len(), top1[0].len());
        for j in 0..k {
            assert_eq!(top4[r][j].0, top1[0][j].0, "top_k row={r} rank={j} id");
            assert_eq!(
                top4[r][j].1.to_bits(),
                top1[0][j].1.to_bits(),
                "top_k row={r} rank={j} bits"
            );
        }
    }
    // Check V1 1-stage W4 draft head (`k = 1` argmax and `k = 40` top-k) on row 0.
    b.upload(&xs[0..h], &mut x1).unwrap();
    let mut d1 = [Vec::new()];
    b.matmul_draft_top_k(&w_gpu, &x1, &mut dummy_logits, 1, vocab, 1, None, &mut d1)
        .unwrap();
    assert_eq!(d1[0].len(), 1);
    assert!(
        (d1[0][0].0 as usize) < vocab,
        "draft argmax id out of range: {}",
        d1[0][0].0
    );
    let mut dk = [Vec::new()];
    b.matmul_draft_top_k(&w_gpu, &x1, &mut dummy_logits, 1, vocab, k, None, &mut dk)
        .unwrap();
    assert_eq!(dk[0].len(), k);
    assert_eq!(
        dk[0][0].0, d1[0][0].0,
        "draft top-k[0] should match draft argmax"
    );
    assert_eq!(
        dk[0][0].1.to_bits(),
        d1[0][0].1.to_bits(),
        "draft top-k[0] value should be bit-identical to draft argmax"
    );
}

#[test]
#[ignore = "micro-benchmark on B60"]
fn lm_head_2stage_qwen4_bench_b60() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");
    let (vocab, h) = (248_320usize, 2048usize);
    let mut rng = Rng(0x2026_5241);
    let (w_bytes, _, _) = random_weights("q6_k", vocab, h, &mut rng);
    let view = QTensor::new("output", G::Q6_K, [h, vocab, 1], &w_bytes).unwrap();
    let t_prep = Instant::now();
    let w = b.prepare_matrix(&view).unwrap();
    eprintln!(
        "lm_head_2stage prepare (248320x2048 Q6_K -> W4G128): {:.1} ms",
        t_prep.elapsed().as_secs_f64() * 1e3
    );
    let xs: Vec<f32> = (0..8 * h).map(|_| rng.f32() * 0.5).collect();
    let mut x = b.alloc(8 * h).unwrap();
    let mut dummy = b.alloc(16).unwrap();
    b.upload(&xs, &mut x).unwrap();
    for m in [1usize, 2, 3, 4, 8] {
        let mut out = vec![Vec::new(); m];
        for _ in 0..5 {
            b.matmul_argmax(&w, &x, &mut dummy, m, vocab, &mut out)
                .unwrap();
        }
        let reps = 50;
        let t0 = Instant::now();
        for _ in 0..reps {
            b.matmul_argmax(&w, &x, &mut dummy, m, vocab, &mut out)
                .unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!(
            "lm_head_2stage 248320x2048 M={m}: {us:6.1} us ({:.2} GB/s eff on 262 MB W4)",
            262.0e6 / (us * 1e3)
        );
    }
    let special_base = Some(248_000u32);
    for (label, kk) in [("draft_argmax(k=1)", 1usize), ("draft_topk(k=40)", 40usize)] {
        let mut out = [Vec::new()];
        for _ in 0..5 {
            b.matmul_draft_top_k(&w, &x, &mut dummy, 1, vocab, kk, special_base, &mut out)
                .unwrap();
        }
        let reps = 50;
        let t0 = Instant::now();
        for _ in 0..reps {
            b.matmul_draft_top_k(&w, &x, &mut dummy, 1, vocab, kk, special_base, &mut out)
                .unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!("lm_head_w4 {label} (248320x2048): {us:6.1} us");
    }
}

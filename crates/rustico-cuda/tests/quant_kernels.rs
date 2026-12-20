//! Dequantization and products of every quantized type with CUDA kernels against the reference
//! dequantization (`rustico_quant`, itself checked against ggml with the fixtures of
//! `tests/golden/dequant/`). Skipped without a GPU.

use std::path::PathBuf;

use rustico_cuda::quant::{self, QMatrix};
use rustico_cuda::{Blas, Device, DeviceBuf, Kernels, MemPool, Stream};
use rustico_gguf::GgmlType;
use rustico_quant::dequantize;

const FIXTURES: &[&str] = &[
    "f16", "bf16", "q4_0", "q8_0", "iq4_nl", "q4_K", "q5_K", "q6_K", "iq2_xxs", "iq2_xs", "iq2_s",
    "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "iq4_xs",
];

struct Gpu {
    k: Kernels,
    s: Stream,
    pool: MemPool,
}

fn gpu() -> Option<Gpu> {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    let d = Device::new(0).unwrap();
    Some(Gpu {
        k: Kernels::load(&d).unwrap(),
        s: d.new_stream().unwrap(),
        pool: MemPool::new(&d, 1 << 30),
    })
}

impl Gpu {
    fn up(&self, v: &[f32]) -> DeviceBuf {
        let mut b = self.pool.alloc(v.len() * 4, &self.s).unwrap();
        b.upload(v, &self.s).unwrap();
        b
    }
    fn down(&self, b: &DeviceBuf, n: usize) -> Vec<f32> {
        let mut v = vec![0.0; n];
        b.download(&mut v, &self.s).unwrap();
        v
    }
}

/// (type, blocks) of a fixture.
fn fixture(name: &str) -> (GgmlType, Vec<u8>) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../tests/golden/dequant/{name}.bin"));
    let b = std::fs::read(&p).unwrap();
    assert_eq!(&b[..4], b"RXD1");
    let ty = GgmlType::from_id(u32::from_le_bytes(b[4..8].try_into().unwrap())).unwrap();
    let nb = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    (ty, b[12..12 + nb * ty.type_size() as usize].to_vec())
}

fn cpu_dequant(ty: GgmlType, bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / ty.type_size() as usize * ty.block_size() as usize;
    let mut y = vec![0.0; n];
    dequantize(ty, bytes, &mut y).unwrap();
    y
}

/// Values of 32 elements per row for the 1-value types, one block otherwise.
fn unit(ty: GgmlType) -> (usize, usize) {
    let bs = ty.block_size() as usize;
    let n = bs.max(32);
    (n, n / bs * ty.type_size() as usize)
}

#[test]
fn dequant_matches_reference() {
    let Some(g) = gpu() else { return };
    for name in FIXTURES {
        let (ty, bytes) = fixture(name);
        let (vals, ubytes) = unit(ty);
        let rows = bytes.len() / ubytes;
        let bytes = &bytes[..rows * ubytes];
        let want = cpu_dequant(ty, bytes);
        let w = QMatrix::upload(&g.pool, &g.s, ty, vals, rows, bytes).unwrap();
        let mut out = g.pool.alloc(rows * vals * 4, &g.s).unwrap();
        quant::dequant(&g.k, &mut out, &w, 0, rows, &g.s).unwrap();
        let got = g.down(&out, rows * vals);
        let (mut exact, mut worst) = (0, 0f64);
        for (r, (a, e)) in got.chunks(vals).zip(want.chunks(vals)).enumerate() {
            let scale = e
                .iter()
                .filter(|v| v.is_finite())
                .fold(0f64, |m, v| m.max(v.abs() as f64));
            for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
                if a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()) {
                    exact += 1;
                    continue;
                }
                assert!(
                    a.is_finite() && e.is_finite(),
                    "{name} row {r} [{i}]: {a} vs {e}"
                );
                worst = worst.max((a as f64 - e as f64).abs() / scale.max(f64::MIN_POSITIVE));
            }
        }
        eprintln!(
            "dequant {name}: {exact}/{} bit-exact, worst rel {worst:.1e}",
            got.len()
        );
        assert!(worst <= 1e-6, "{name}: {worst:.2e}");
    }
}

/// Deterministic values in [-1, 1].
fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect()
}

/// A `rows × cols` matrix made of the fixture's finite units (repeated as needed).
fn matrix_from_fixture(
    name: &str,
    rows: usize,
    units_per_row: usize,
) -> (GgmlType, Vec<u8>, Vec<f32>) {
    // Random f16/bf16 fixtures are mostly huge or non-finite: use plain values instead.
    let plain = |ty: GgmlType, enc: fn(f32) -> Vec<u8>| {
        let v = data(rows * units_per_row * 32, 21);
        let bytes: Vec<u8> = v.iter().flat_map(|&x| enc(x)).collect();
        let w = cpu_dequant(ty, &bytes);
        (ty, bytes, w)
    };
    match name {
        "f32" => return plain(GgmlType::F32, |x| x.to_le_bytes().to_vec()),
        "bf16" => {
            return plain(GgmlType::BF16, |x| {
                ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec()
            });
        }
        "f16" => return plain(GgmlType::F16, |x| f16_bits(x).to_le_bytes().to_vec()),
        _ => {}
    }
    let (ty, bytes) = fixture(name);
    let (vals, ubytes) = unit(ty);
    let units: Vec<&[u8]> = bytes
        .chunks_exact(ubytes)
        .filter(|u| {
            cpu_dequant(ty, u)
                .iter()
                .all(|v| v.is_finite() && v.abs() < 1e4)
        })
        .collect();
    assert!(!units.is_empty(), "{name}: no finite units");
    let mut out = Vec::new();
    for i in 0..rows * units_per_row {
        out.extend_from_slice(units[(i * 7) % units.len()]);
    }
    let w = cpu_dequant(ty, &out);
    assert_eq!(w.len(), rows * units_per_row * vals);
    (ty, out, w)
}

/// |got − want| ≤ tol · Σ|w·x| per output (the products' magnitude, robust to cancellation).
fn check_product(
    what: &str,
    got: &[f32],
    w: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    tol: f64,
) {
    let n = x.len() / cols;
    let mut worst = 0f64;
    for t in 0..n {
        let xt = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let exact: f64 = wr.iter().zip(xt).map(|(&a, &b)| a as f64 * b as f64).sum();
            let mag: f64 = wr
                .iter()
                .zip(xt)
                .map(|(&a, &b)| (a as f64 * b as f64).abs())
                .sum();
            let e = (got[t * rows + r] as f64 - exact).abs() / mag.max(f64::MIN_POSITIVE);
            worst = worst.max(e);
        }
    }
    eprintln!("{what}: worst {worst:.1e}");
    assert!(worst <= tol, "{what}: {worst:.2e} > {tol:.0e}");
}

#[test]
fn matvec_and_matmul_match_reference() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    blas.exact = true; // the f32 matvec; the integer-dot one is checked by `mmvq_matches_q8_1`
    let mut names: Vec<&str> = FIXTURES.to_vec();
    names.push("f32");
    for name in names {
        let rows = 37;
        let units_per_row = if name.starts_with('q') && name.ends_with('0')
            || name == "iq4_nl"
            || ["f32", "f16", "bf16"].contains(&name)
        {
            16 // 512 columns of 32-value units
        } else {
            2 // 512 columns of 256-value blocks
        };
        let (ty, bytes, w) = matrix_from_fixture(name, rows, units_per_row);
        let cols = w.len() / rows;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        // 1 token, a partial chunk, two chunks (matvec) and a prefill batch (SGEMM).
        for n in [1usize, 3, 13, 40] {
            let x = data(n * cols, n as u32);
            let xb = g.up(&x);
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
            let got = g.down(&yb, n * rows);
            check_product(
                &format!("{name} × {n} tokens"),
                &got,
                &w,
                &x,
                rows,
                cols,
                1e-5,
            );
        }
    }
    g.pool.trim();
}

/// SGEMM over several weight tiles (64 MB of f32 each).
#[test]
fn matmul_spans_tiles() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    let (rows, cols, n) = (9000, 2048, 20);
    let w = data(rows * cols, 11);
    let bytes: Vec<u8> = w
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let wq = cpu_dequant(GgmlType::BF16, &bytes);
    let qm = QMatrix::upload(&g.pool, &g.s, GgmlType::BF16, cols, rows, &bytes).unwrap();
    let x = data(n * cols, 12);
    let xb = g.up(&x);
    let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
    // Exact: f32 SGEMM. Default: TF32 tensor cores (inputs rounded to a 10-bit mantissa,
    // 2^-11 relative per product, f32 accumulation).
    for (exact, tol) in [(true, 1e-5), (false, 2e-3)] {
        blas.exact = exact;
        quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
        check_product(
            &format!("bf16 9000×2048 × 20 (exact {exact})"),
            &g.down(&yb, n * rows),
            &wq,
            &x,
            rows,
            cols,
            tol,
        );
    }
}

/// f32 → f16 bits (round to nearest even; flushes values below the normal range to zero).
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    let mut h = (exp as u32) << 10 | mant >> 13;
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Decode matvec (1 token) bandwidth on qwen4exp shapes, and prefill SGEMM throughput.
#[test]
#[ignore = "micro-benchmark"]
fn bench_quant_products() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    let d = g.k.device();
    let (t0, t1) = (d.new_event(true).unwrap(), d.new_event(true).unwrap());
    println!(
        "| type | shape | tokens | µs | weight GB/s | GFLOP/s |\n|---|---|---:|---:|---:|---:|"
    );
    // (fixture, rows, units per row): attn_qkv_gate 2048→12288, an expert 2048→512, output-like.
    let cases = [
        ("q4_K", 12288, 8),
        ("q5_K", 12288, 8),
        ("iq4_xs", 12288, 8),
        ("q6_K", 2048, 16),
        ("q8_0", 512, 64),
        ("iq3_xxs", 512, 8),
        ("iq2_xxs", 512, 8),
        ("iq3_s", 512, 8),
        ("iq1_m", 512, 8),
        ("bf16", 8192, 64),
    ];
    let exact = std::env::var("RUSTICO_EXACT_MATVEC").is_ok();
    blas.exact = exact;
    println!(
        "({} matvec for ≤ 16 tokens)",
        if exact { "f32" } else { "q8_1 + dp4a" }
    );
    let cases = [
        cases.as_slice(),
        &[("q6_K", 248320, 8), ("iq3_s", 512, 8), ("iq2_s", 512, 8)],
        // Small decode products of the profile (`docs/bench/2026-12-18-dense-kernels.md`):
        // hc_*_up 256→8192 and hc_*_down_inject 8192→260 (Q8_0), the router 2048→256 (F32),
        // ssm_beta_alpha 2048→64, indexer.k_proj 2048→128, attn_k/v 2048→512 (BF16).
        &[
            ("q8_0", 8192, 8),
            ("q8_0", 260, 256),
            ("q8_0", 2048, 16),
            ("f32", 256, 64),
            ("bf16", 64, 64),
            ("bf16", 128, 64),
            ("bf16", 512, 64),
        ],
    ]
    .concat();
    let only = std::env::var("RUSTICO_BENCH_ONLY_SMALL").is_ok();
    for (name, rows, upr) in cases {
        // The small products above, and the 2048-column expert products (gate/up).
        if only && !(rows <= 512 && upr == 64 || name == "q8_0" && upr != 64 || rows == 512) {
            continue;
        }
        let (ty, bytes, _) = matrix_from_fixture(name, rows, upr);
        let cols = bytes.len() / rows / ty.type_size() as usize * ty.block_size() as usize;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        for n in [1usize, 8, 64, 512] {
            let xb = g.up(&data(n * cols, 3));
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            let iters = if n >= 64 { 10 } else { 100 };
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
            g.s.record(&t0).unwrap();
            for _ in 0..iters {
                quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
            }
            g.s.record(&t1).unwrap();
            t1.synchronize().unwrap();
            let us = t0.elapsed_ms(&t1).unwrap() as f64 * 1e3 / iters as f64;
            println!(
                "| {} | {cols}→{rows} | {n} | {us:.1} | {:.0} | {:.0} |",
                ty.name(),
                qm.bytes() as f64 / us / 1e3,
                2.0 * (rows * cols * n) as f64 / us / 1e3
            );
        }
    }
}

/// ggml's `quantize_q8_1` on the host: per 32 values d = amax / 127 (stored as f16),
/// q = round(x / d) half away from zero; returns the values the kernel multiplies (q · f16(d)).
fn q8_1_values(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let dh = rustico_quant::f16_to_f32(f16_bits(d));
        for &v in b {
            let q = if amax == 0.0 { 0.0 } else { (v / d).round() };
            out.push(q * dh);
        }
    }
    out
}

/// The integer-dot matvec (q8_1 activations, `dp4a`) of every type that has one, against the
/// exact product of the dequantized weights with the q8_1-rounded activations. The IQ types
/// round their integer partial sums as ggml does (`sumi * ls / 8` and similar), hence a wider
/// tolerance for them.
#[test]
fn mmvq_matches_q8_1() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    for name in [
        "q8_0", "q4_K", "q5_K", "q6_K", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m",
        "iq4_xs",
    ] {
        let rows = 37;
        let upr = if name == "q8_0" { 16 } else { 2 };
        let (ty, bytes, w) = matrix_from_fixture(name, rows, upr);
        assert!(quant::has_mmvq(ty), "{name}");
        let cols = w.len() / rows;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        for n in [1usize, 2, 3, 6, 13] {
            let x = data(n * cols, 7 + n as u32);
            let xb = g.up(&x);
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
            let got = g.down(&yb, n * rows);
            // Measured: ≤ 3e-8 for the exact types, ≤ 7e-6 for IQ2_*/IQ3_XXS (integer rounding).
            let tol = if name.starts_with("iq2") || name == "iq3_xxs" {
                2e-5
            } else {
                1e-6
            };
            check_product(
                &format!("mmvq {name} × {n} tokens"),
                &got,
                &w,
                &q8_1_values(&x),
                rows,
                cols,
                tol,
            );
        }
    }
    g.pool.trim();
}

/// The int8 tensor-core product (MMQ, batches above the matvec range) of every type that has
/// one, against the exact product of the dequantized weights with the q8_1-rounded activations.
/// 70 rows and up to 130 tokens: partial row and token tiles.
#[test]
fn mmq_matches_q8_1() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    for name in [
        "q4_0", "q8_0", "iq4_nl", "q4_K", "q5_K", "q6_K", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs",
        "iq3_s", "iq1_s", "iq1_m", "iq4_xs",
    ] {
        let rows = 70;
        let (ty, _) = fixture(name);
        let upr = if ty.block_size() == 32 { 16 } else { 2 };
        let (ty, bytes, w) = matrix_from_fixture(name, rows, upr);
        let cols = w.len() / rows;
        assert!(quant::has_mmq(&g.k, ty, cols), "{name}");
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        for n in [17usize, 64, 130] {
            let x = data(n * cols, 3 + n as u32);
            let xb = g.up(&x);
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &xb, n, &g.s).unwrap();
            let got = g.down(&yb, n * rows);
            check_product(
                &format!("mmq {name} × {n} tokens"),
                &got,
                &w,
                &q8_1_values(&x),
                rows,
                cols,
                1e-5,
            );
        }
    }
    g.pool.trim();
}

/// The one-token integer-dot product (one row per warp when the row needs at most 32 threads)
/// gives, bit for bit, the row the multi-token kernels give for the same token: decode and the
/// verification of drafted tokens round alike. Short rows (Q8_0 256, the K and IQ types at 512)
/// and long ones.
#[test]
fn mmvq_one_token_matches_batch_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    for (name, upr) in [
        ("q8_0", 8),
        ("q8_0", 16),
        ("q4_K", 2),
        ("q6_K", 2),
        ("q6_K", 8),
        ("iq2_s", 2),
        ("iq3_s", 2),
        ("iq3_s", 4),
        ("iq1_m", 2),
        ("iq4_xs", 2),
    ] {
        let rows = 37;
        let (ty, bytes, w) = matrix_from_fixture(name, rows, upr);
        let cols = w.len() / rows;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        for n in [2usize, 3, 8] {
            let x = data(n * cols, 31 + n as u32);
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &g.up(&x), n, &g.s).unwrap();
            let batch = g.down(&yb, n * rows);
            for t in 0..n {
                let mut y1 = g.pool.alloc(rows * 4, &g.s).unwrap();
                let xt = g.up(&x[t * cols..(t + 1) * cols]);
                quant::matmul(&g.k, &mut blas, &mut y1, &qm, &xt, 1, &g.s).unwrap();
                let one = g.down(&y1, rows);
                for r in 0..rows {
                    assert_eq!(
                        one[r].to_bits(),
                        batch[t * rows + r].to_bits(),
                        "{name} {cols} cols, {n} tokens, token {t} row {r}"
                    );
                }
            }
        }
        eprintln!("mmvq {name} {cols} cols: one token = batch row, bit for bit");
    }
    g.pool.trim();
}

/// The f32 matvec of the 1-value types (16-byte loads) against a host emulation of its exact
/// arithmetic: lane l sums the 32-value chunks l, l + 32, … of the row, each a chain of fused
/// multiply-adds from 0 added to the lane's total, then the warp's xor-butterfly sum.
#[test]
fn f32_matvec_matches_its_arithmetic_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    blas.exact = true;
    for name in ["f32", "bf16", "f16"] {
        let rows = 37;
        let (ty, bytes, w) = matrix_from_fixture(name, rows, 64);
        let cols = w.len() / rows;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        let x = data(cols, 77);
        let mut yb = g.pool.alloc(rows * 4, &g.s).unwrap();
        quant::matmul(&g.k, &mut blas, &mut yb, &qm, &g.up(&x), 1, &g.s).unwrap();
        let got = g.down(&yb, rows);
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut lane = [0f32; 32];
            for (l, acc) in lane.iter_mut().enumerate() {
                let mut sb = l;
                while sb < cols / 32 {
                    let mut s = 0f32;
                    for j in 0..32 {
                        s = wr[sb * 32 + j].mul_add(x[sb * 32 + j], s);
                    }
                    *acc += s;
                    sb += 32;
                }
            }
            let mut o = 16;
            while o > 0 {
                let prev = lane;
                for l in 0..32 {
                    lane[l] = prev[l] + prev[l ^ o];
                }
                o >>= 1;
            }
            assert_eq!(got[r].to_bits(), lane[0].to_bits(), "{name} row {r}");
        }
        eprintln!("matvec {name} {cols} cols: bit-exact");
    }
    g.pool.trim();
}

/// Fast coalesced dense matvec (`matvec_dense_1_*` vs `matvec_dense_4_*` vs `matvec_dense_*`,
/// K4.3/K5): one-token decode must produce the exact same f32 bits as every row of a multi-token
/// verification batch (`n = 2..8`) so greedy speculative decoding is bit-identical.
#[test]
fn dense_matvec_one_token_matches_batch_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut blas = Blas::new(&g.pool, &g.s).unwrap();
    blas.exact = false;
    for name in ["f32", "bf16", "f16"] {
        let rows = 37;
        let (ty, bytes, w) = matrix_from_fixture(name, rows, 64);
        let cols = w.len() / rows;
        let qm = QMatrix::upload(&g.pool, &g.s, ty, cols, rows, &bytes).unwrap();
        for n in [2usize, 3, 4, 5, 8] {
            let x = data(n * cols, 83 + n as u32);
            let mut yb = g.pool.alloc(n * rows * 4, &g.s).unwrap();
            quant::matmul(&g.k, &mut blas, &mut yb, &qm, &g.up(&x), n, &g.s).unwrap();
            let batch = g.down(&yb, n * rows);
            for t in 0..n {
                let mut y1 = g.pool.alloc(rows * 4, &g.s).unwrap();
                let xt = g.up(&x[t * cols..(t + 1) * cols]);
                quant::matmul(&g.k, &mut blas, &mut y1, &qm, &xt, 1, &g.s).unwrap();
                let one = g.down(&y1, rows);
                for r in 0..rows {
                    assert_eq!(
                        one[r].to_bits(),
                        batch[t * rows + r].to_bits(),
                        "matvec_dense {name} {cols} cols, {n} tokens, token {t} row {r}"
                    );
                }
            }
        }
        eprintln!("matvec_dense {name} {cols} cols: one token = batch row, bit for bit");
    }
    g.pool.trim();
}

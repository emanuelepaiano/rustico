use rustico_gguf::GgmlType;
use rustico_quant::{QK_K, dequantize};

use super::*;

const TYPES: [GgmlType; 10] = [
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ1_M,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ4_XS,
];

/// Deterministic pseudo-random bytes.
fn rand_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect()
}

fn block_bytes(ty: GgmlType) -> usize {
    ty.type_size() as usize
}

/// Random super-blocks of `ty` with sane f16 scales (random bytes elsewhere: every grid index and
/// sign pattern is valid).
fn rand_row(ty: GgmlType, nb: usize, seed: u64) -> Vec<u8> {
    let bs = block_bytes(ty);
    let mut r = rand_bytes(nb * bs, seed);
    let scale = rand_bytes(nb, seed ^ 77);
    for (b, &s) in r.chunks_exact_mut(bs).zip(&scale) {
        // f16 in [2^-8, 2^-7): exponent 7, random mantissa.
        let h: u16 = (7 << 10) | ((s as u16) << 2);
        match ty {
            GgmlType::IQ1_M => {
                // The f16 scale lives in the top nibbles of the 4 scale words (bytes 48..56).
                for i in 0..4 {
                    let w = u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
                    let nib = (h >> (4 * i)) & 0xf;
                    let w = (w & 0x0fff) | (nib << 12);
                    b[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                b[0..2].copy_from_slice(&h.to_le_bytes());
                b[2..4].copy_from_slice(&(h ^ 0x0155).to_le_bytes());
            }
            GgmlType::Q6_K => b[208..210].copy_from_slice(&h.to_le_bytes()),
            _ => b[0..2].copy_from_slice(&h.to_le_bytes()),
        }
    }
    r
}

fn rand_x(n: usize, seed: u64) -> Vec<f32> {
    rand_bytes(2 * n, seed)
        .chunks(2)
        .map(|b| (u16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0 - 1.0) * 3.0)
        .collect()
}

fn q8(x: &[f32]) -> Vec<BlockQ8K> {
    let mut y = vec![BlockQ8K::default(); x.len() / QK_K];
    quantize_q8k(x, &mut y);
    y
}

#[test]
fn q8k_matches_ggml_rounding() {
    let x = rand_x(512, 3);
    let y = q8(&x);
    let fake = crate::reference::ggml_round::q8_k(&x);
    for (b, y) in y.iter().enumerate() {
        for j in 0..QK_K {
            assert_eq!(y.qs[j] as f32 * y.d, fake[b * QK_K + j], "value {j}");
        }
        for k in 0..16 {
            let s: i16 = y.qs[16 * k..16 * k + 16].iter().map(|&v| v as i16).sum();
            assert_eq!(y.bsums[k], s);
        }
    }
    let z = q8(&[0.0; 256]);
    assert_eq!(z[0].d, 0.0);
}

#[test]
fn scalar_matches_dequantized_dot() {
    for ty in TYPES {
        for nb in [1usize, 2, 8] {
            let n = nb * QK_K;
            let row = rand_row(ty, nb, ty as u64 * 31 + nb as u64);
            let x = rand_x(n, nb as u64 + 5);
            let y = q8(&x);
            let mut w = vec![0f32; n];
            dequantize(ty, &row, &mut w).unwrap();
            let xr: Vec<f32> = y
                .iter()
                .flat_map(|b| b.qs.iter().map(move |&q| q as f32 * b.d))
                .collect();
            let want: f64 = w.iter().zip(&xr).map(|(&a, &b)| a as f64 * b as f64).sum();
            let scale: f64 = w
                .iter()
                .zip(&xr)
                .map(|(&a, &b)| (a as f64 * b as f64).abs())
                .sum();
            let got = scalar::dot_fn(ty).unwrap()(&row, &y) as f64;
            let err = (got - want).abs() / scale.max(1e-30);
            assert!(
                err < 1e-5,
                "{ty:?} nb {nb}: {got} vs {want} (rel {err:.1e})"
            );
        }
    }
}

#[test]
fn avx2_is_bit_identical_to_scalar() {
    if !avx2::available() {
        eprintln!("no AVX2: skipped");
        return;
    }
    for ty in TYPES {
        // (`implementation` is "avx512" on CPUs with AVX-512: the AVX2 kernels are taken here
        // directly.)
        assert!(matches!(implementation(ty), "avx2" | "avx512"));
        bit_identical(ty, avx2::dot_fn(ty).unwrap());
    }
}

fn bit_identical(ty: GgmlType, f: DotFn) {
    for seed in 0..20u64 {
        let nb = 1 + (seed as usize % 8);
        let row = rand_row(ty, nb, seed * 7 + ty as u64);
        let y = q8(&rand_x(nb * QK_K, seed + 100));
        let a = scalar::dot_fn(ty).unwrap()(&row, &y);
        let b = f(&row, &y);
        assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} seed {seed}: {a} vs {b}");
    }
}

#[test]
fn avx512_is_bit_identical_to_scalar() {
    if !avx512::available() {
        eprintln!("no AVX-512 VNNI: skipped");
        return;
    }
    for ty in TYPES {
        // The K-quants and IQ4_XS stay on AVX2 (memory-bound, as fast or faster).
        let Some(f) = avx512::dot_fn(ty) else {
            assert!(
                matches!(
                    ty,
                    GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS
                ) && implementation(ty) == "avx2",
                "{ty:?}"
            );
            continue;
        };
        assert_eq!(implementation(ty), "avx512");
        bit_identical(ty, f);
    }
}

#[test]
fn avx512_multi_token_is_bit_identical_to_scalar() {
    if !avx512::available() {
        eprintln!("no AVX-512 VNNI: skipped");
        return;
    }
    for ty in TYPES {
        let Some(fm) = avx512::dot_multi_fn(ty) else {
            continue;
        };
        let fs = scalar::dot_fn(ty).unwrap();
        for &nt in &[1usize, 2, 3, 4, 5, 6, 7, 8, 11] {
            let nb = 1 + (nt % 8);
            let row = rand_row(ty, nb, nt as u64 * 17 + ty as u64);
            let ys_owned: Vec<Vec<BlockQ8K>> = (0..nt)
                .map(|t| q8(&rand_x(nb * QK_K, 1000 + t as u64 * 13 + ty as u64)))
                .collect();
            let ys: Vec<&[BlockQ8K]> = ys_owned.iter().map(|v| v.as_slice()).collect();
            let mut got = vec![0f32; nt];
            fm(&row, &ys, &mut got);
            for t in 0..nt {
                let want = fs(&row, ys[t]);
                assert_eq!(
                    got[t].to_bits(),
                    want.to_bits(),
                    "{ty:?} nt={nt} t={t}: got={} want={}",
                    got[t],
                    want
                );
            }
        }
    }
}

#[test]
fn matvec_rows_and_unsupported() {
    let ty = GgmlType::IQ3_S;
    let rb = block_bytes(ty) * 2;
    let w = rand_row(ty, 2 * 5, 9);
    let y = q8(&rand_x(2 * QK_K, 4));
    let f = dot_fn(ty).unwrap();
    let mut out = [0f32; 3];
    matvec_rows(f, &w, rb, 2, &y, &mut out);
    for (i, &o) in out.iter().enumerate() {
        assert_eq!(o, f(&w[(2 + i) * rb..(3 + i) * rb], &y));
    }
    assert!(!supported(GgmlType::F32));
    assert_eq!(implementation(GgmlType::F32), "none");
}

mod experts_ffn {
    use super::*;
    use crate::kernels::experts::{CpuExperts, ExpertLayer, ExpertTensor, Pair};
    use crate::threads::ThreadPool;

    const NE: usize = 512;
    const FF: usize = 256;
    const NX: usize = 5;

    fn tensor(ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> ExpertTensor<'_> {
        ExpertTensor {
            ty,
            rows,
            cols,
            data,
        }
    }

    /// Serial reference with the same quantization: scalar dots, f32 SwiGLU.
    fn serial(l: &ExpertLayer<'_>, x: &[f32], e: usize) -> Vec<f32> {
        let y = q8(x);
        let dot = |t: &ExpertTensor<'_>, r: usize, y: &[BlockQ8K]| {
            let rb = t.row_bytes();
            let base = e * t.expert_bytes();
            scalar::dot_fn(t.ty).unwrap()(&t.data[base + r * rb..base + (r + 1) * rb], y)
        };
        let act: Vec<f32> = (0..FF)
            .map(|r| {
                let g = dot(&l.gate, r, &y);
                g / (1.0 + (-g).exp()) * dot(&l.up, r, &y)
            })
            .collect();
        let a = q8(&act);
        (0..NE).map(|r| dot(&l.down, r, &a)).collect()
    }

    #[test]
    fn matches_serial_reference_and_f32() {
        let n_exp = 6;
        let (tg, tu, td) = (GgmlType::IQ3_S, GgmlType::IQ2_S, GgmlType::Q4_K);
        let gb = rand_row(tg, n_exp * FF * NE / QK_K, 1);
        let ub = rand_row(tu, n_exp * FF * NE / QK_K, 2);
        let db = rand_row(td, n_exp * NE * FF / QK_K, 3);
        let l = ExpertLayer {
            gate: tensor(tg, FF, NE, &gb),
            up: tensor(tu, FF, NE, &ub),
            down: tensor(td, NE, FF, &db),
        };
        l.check().unwrap();
        let x: Vec<f32> = rand_x(NX * NE, 11).iter().map(|v| v * 0.1).collect();
        // Tokens 0..5, 2 experts each, some experts shared.
        let pairs: Vec<Pair> = (0..NX as u32)
            .flat_map(|t| {
                [(t % 4, 0), ((t + 2) % 6, 1)].map(|(e, r)| Pair {
                    expert: e,
                    token: t,
                    slot: 2 * t + r,
                })
            })
            .collect();
        for threads in [1, 3, 8] {
            let cpu = CpuExperts::new(ThreadPool::new(threads, None));
            let mut out = vec![0f32; 2 * NX * NE];
            cpu.run(&l, &x, &pairs, &mut out);
            for p in &pairs {
                let t = p.token as usize;
                let want = serial(&l, &x[t * NE..(t + 1) * NE], p.expert as usize);
                let got = &out[p.slot as usize * NE..(p.slot as usize + 1) * NE];
                assert_eq!(got, &want[..], "threads {threads}, pair {p:?}");
            }
        }

        // Loose check against the f32 FFN of the dequantized weights (catches layout errors).
        let deq = |t: &ExpertTensor<'_>, e: usize| {
            let mut v = vec![0f32; t.rows * t.cols];
            dequantize(
                t.ty,
                &t.data[e * t.expert_bytes()..(e + 1) * t.expert_bytes()],
                &mut v,
            )
            .unwrap();
            v
        };
        let p = pairs[3];
        let e = p.expert as usize;
        let (g, u, d) = (deq(&l.gate, e), deq(&l.up, e), deq(&l.down, e));
        let xt = &x[p.token as usize * NE..][..NE];
        let mv = |w: &[f32], x: &[f32], rows: usize| -> Vec<f32> {
            w.chunks(x.len())
                .take(rows)
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let (gv, uv) = (mv(&g, xt, FF), mv(&u, xt, FF));
        let act: Vec<f32> = gv
            .iter()
            .zip(&uv)
            .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let want = mv(&d, &act, NE);
        let cpu = CpuExperts::new(ThreadPool::new(2, None));
        let mut out = vec![0f32; 2 * NX * NE];
        cpu.run(&l, &x, &pairs, &mut out);
        let got = &out[p.slot as usize * NE..][..NE];
        let norm = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(err / norm < 0.05, "relative L2 error {}", err / norm);
    }
}

/// Single-thread throughput of each kernel on cache-resident rows (`--ignored --nocapture`).
#[test]
#[ignore = "micro-benchmark"]
fn kernel_throughput() {
    for ty in TYPES {
        let nb = 8; // 2048 values per row
        let rows = 256;
        let w = rand_row(ty, nb * rows, 1);
        let y = q8(&rand_x(nb * QK_K, 2));
        let rb = w.len() / rows;
        let mut fns = vec![("scalar", scalar::dot_fn(ty).unwrap())];
        fns.extend(avx2::dot_fn(ty).map(|f| ("avx2", f)));
        fns.extend(avx512::dot_fn(ty).map(|f| ("avx512", f)));
        for (name, f) in fns {
            let mut out = vec![0f32; rows];
            let t0 = std::time::Instant::now();
            let reps = 200;
            for _ in 0..reps {
                matvec_rows(f, &w, rb, 0, &y, &mut out);
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "{ty:?} {name}: {:.2} GB/s ({:.0} ns/row)",
                (w.len() * reps) as f64 / dt / 1e9,
                dt * 1e9 / (rows * reps) as f64
            );
            std::hint::black_box(&out);
        }
        let Some(f) = dot_multi_fn(ty) else { continue };
        for nt in [1, 8] {
            let (ys, reps) = (vec![&y[..]; nt], 100);
            let mut out = vec![0f32; nt];
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for row in w.chunks_exact(rb) {
                    f(row, &ys, &mut out);
                    std::hint::black_box(&out);
                }
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / (rows * reps * nt) as f64;
            eprintln!("{ty:?} avx512, {nt} tokens a row: {ns:.0} ns/row/token");
        }
    }
}

#[test]
fn host_bytes_and_calibration() {
    use crate::kernels::experts::{
        ExpertLayer, ExpertTensor, HostBytes, HostOptions, calibrate_threads,
    };
    let src = rand_row(GgmlType::IQ2_S, 64, 5);
    for o in [
        HostOptions::default(),
        HostOptions {
            hugepages: false,
            mlock: false,
            prefault: true,
        },
        HostOptions {
            hugepages: true,
            mlock: false,
            prefault: false,
        },
    ] {
        let h = HostBytes::new(&src, o).unwrap();
        assert_eq!(h.bytes(), &src[..]);
    }
    // 4 experts of 256 × 512 (IQ2_S) and 512 × 256 down.
    let g = rand_row(GgmlType::IQ2_S, 4 * 512, 6);
    let d = rand_row(GgmlType::IQ2_S, 4 * 512, 7);
    let t = |data| ExpertTensor {
        ty: GgmlType::IQ2_S,
        rows: 256,
        cols: 512,
        data,
    };
    let l = ExpertLayer {
        gate: t(&g),
        up: t(&g),
        down: ExpertTensor {
            rows: 512,
            cols: 256,
            ..t(&d)
        },
    };
    l.check().unwrap();
    let (pick, times) = calibrate_threads(&[l], 2, &[1, 2], 10.0);
    assert_eq!(pick, 1, "tolerance 1000%: the fewest threads");
    assert_eq!(times.len(), 2);
    // A pool of 4 · n_used experts, capped at the 4 the layer has: still a finite median.
    assert!(
        times.iter().all(|t| t.1.is_finite() && t.1 > 0.0),
        "{times:?}"
    );
}

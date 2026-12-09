//! Basic kernels against the CPU reference (`rustico_cpu::reference`), with the tolerances of
//! each op (relative to the largest magnitude of the expected output). Skipped without a GPU.

use rustico_backend::blocks::Rope;
use rustico_cpu::reference::{Matrix, RopeExt, moe::softmax, rms_norm, rms_norm_groups, silu};
use rustico_cuda::ops::{self, RowType};
use rustico_cuda::{Device, DeviceBuf, Kernels, MemPool, Stream};
use rustico_gguf::GgmlType;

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
    fn up<T: rustico_cuda::Scalar>(&self, v: &[T]) -> DeviceBuf {
        let mut b = self.pool.alloc(std::mem::size_of_val(v), &self.s).unwrap();
        b.upload(v, &self.s).unwrap();
        b
    }
    fn down(&self, b: &DeviceBuf, n: usize) -> Vec<f32> {
        let mut v = vec![0.0; n];
        b.download(&mut v, &self.s).unwrap();
        v
    }
}

/// Deterministic values in [-r, r].
fn data(n: usize, seed: u32, r: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * r
        })
        .collect()
}

/// max |got − want| / max |want|.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs() as f64));
    let err = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&g, &w)| m.max((g as f64 - w as f64).abs()));
    err / scale.max(f64::MIN_POSITIVE)
}

fn check(what: &str, got: &[f32], want: &[f32], tol: f64) {
    let e = rel_err(got, want);
    eprintln!("{what}: rel err {e:.2e} (tolerance {tol:.0e})");
    assert!(e <= tol, "{what}: {e:.3e} > {tol:.0e}");
}

#[test]
fn rms_norm_matches_reference() {
    let Some(g) = gpu() else { return };
    // Plain rows (n_embd), per-head weights (head_dim groups), long rows, and no weight.
    for &(ncols, nrows, w_rows) in &[(2048, 7, 1), (256, 32 * 3, 32), (8192, 2, 1), (100, 5, 0)] {
        let x = data(ncols * nrows, 1, 3.0);
        let w = data(ncols * w_rows.max(1), 2, 1.5);
        let mut want = vec![0.0; x.len()];
        for (r, (xr, yr)) in x.chunks(ncols).zip(want.chunks_mut(ncols)).enumerate() {
            let wr = (w_rows > 0).then(|| &w[(r % w_rows) * ncols..][..ncols]);
            rms_norm(xr, wr, 1e-6, yr);
        }
        let (xb, wb) = (g.up(&x), g.up(&w));
        let mut yb = g.pool.alloc(x.len() * 4, &g.s).unwrap();
        let wo = (w_rows > 0).then_some((&wb, w_rows));
        ops::rms_norm_f32(&g.k, &mut yb, &xb, wo, ncols, nrows, 1e-6, &g.s).unwrap();
        let got = g.down(&yb, x.len());
        check(
            &format!("rms_norm {nrows}×{ncols} w_rows {w_rows}"),
            &got,
            &want,
            1e-6,
        );
    }
    // rms_norm_groups with a weight per group (hyper-connection streams).
    let (group, groups) = (2048, 4);
    let x = data(group * groups, 3, 2.0);
    let w = data(group * groups, 4, 1.0);
    let mut want = vec![0.0; x.len()];
    rms_norm_groups(&x, &w, group, 1e-6, &mut want);
    let (xb, wb) = (g.up(&x), g.up(&w));
    let mut yb = g.pool.alloc(x.len() * 4, &g.s).unwrap();
    ops::rms_norm_f32(
        &g.k,
        &mut yb,
        &xb,
        Some((&wb, groups)),
        group,
        groups,
        1e-6,
        &g.s,
    )
    .unwrap();
    check("rms_norm groups", &g.down(&yb, x.len()), &want, 1e-6);
}

#[test]
fn softmax_matches_reference() {
    let Some(g) = gpu() else { return };
    for &(ncols, nrows) in &[(256, 9), (3000, 2), (7, 3)] {
        let x = data(ncols * nrows, 5, 20.0);
        let want: Vec<f32> = x.chunks(ncols).flat_map(softmax).collect();
        let xb = g.up(&x);
        let mut yb = g.pool.alloc(x.len() * 4, &g.s).unwrap();
        ops::softmax_f32(&g.k, &mut yb, &xb, ncols, nrows, &g.s).unwrap();
        check(
            &format!("softmax {nrows}×{ncols}"),
            &g.down(&yb, x.len()),
            &want,
            1e-6,
        );
    }
}

#[test]
fn swiglu_and_add_match_reference() {
    let Some(g) = gpu() else { return };
    let n = 512 * 37 + 3;
    let (gate, up) = (data(n, 6, 12.0), data(n, 7, 4.0));
    let want: Vec<f32> = gate.iter().zip(&up).map(|(&a, &b)| silu(a) * b).collect();
    let (gb, ub) = (g.up(&gate), g.up(&up));
    let mut ob = g.pool.alloc(n * 4, &g.s).unwrap();
    ops::swiglu_f32(&g.k, &mut ob, &gb, &ub, n, &g.s).unwrap();
    check("swiglu", &g.down(&ob, n), &want, 1e-6);

    let mut yb = g.up(&gate);
    ops::add_assign_f32(&g.k, &mut yb, &ub, n, &g.s).unwrap();
    let want: Vec<f32> = gate.iter().zip(&up).map(|(&a, &b)| a + b).collect();
    assert_eq!(g.down(&yb, n), want, "add is exact");
}

#[test]
fn rope_matches_reference() {
    let Some(g) = gpu() else { return };
    let (n_heads, head_dim) = (4, 256);
    // Positions spread up to 32k (larger angles, larger cos/sin argument reduction).
    let positions: Vec<i32> = vec![0, 1, 2, 17, 511, 4096, 20000, 32767];
    let ropes = [
        // qwen4exp: interleaved M-RoPE, partial rotation.
        Rope {
            n_dims: 64,
            freq_base: 1e7,
            sections: [11, 11, 10, 0],
            interleaved: true,
        },
        // Plain NeoX, full rotation.
        Rope {
            n_dims: 256,
            freq_base: 1e4,
            sections: [0; 4],
            interleaved: false,
        },
        // Contiguous M-RoPE sections.
        Rope {
            n_dims: 128,
            freq_base: 1e6,
            sections: [24, 20, 20, 0],
            interleaved: false,
        },
    ];
    for rope in &ropes {
        let nt = positions.len();
        let x = data(nt * n_heads * head_dim, 8, 2.0);
        // Text positions, except one token with distinct (t, h, w, e) to exercise the sections.
        let mut pos: Vec<i32> = positions.iter().flat_map(|&p| [p, p, p, 0]).collect();
        pos[4..8].copy_from_slice(&[5, 9, 13, 2]);
        let mut want = x.clone();
        let mut cache = Vec::new();
        for (t, xt) in want.chunks_mut(n_heads * head_dim).enumerate() {
            rope.cache(pos[4 * t..4 * t + 4].try_into().unwrap(), &mut cache);
            rope.apply(xt, head_dim, &cache);
        }
        let (mut xb, pb) = (g.up(&x), g.up(&pos));
        ops::rope_f32(&g.k, &mut xb, &pb, rope, n_heads, head_dim, nt, &g.s).unwrap();
        let got = g.down(&xb, x.len());
        check(
            &format!("rope n_dims {} sections {:?}", rope.n_dims, rope.sections),
            &got,
            &want,
            2e-6,
        );
    }
}

#[test]
fn get_rows_matches_reference() {
    let Some(g) = gpu() else { return };
    let (rows, ncols) = (50, 96);
    let ids: Vec<u32> = vec![0, 49, 7, 7, 23];
    let vals = data(rows * ncols, 9, 100.0);
    for ty in [RowType::F32, RowType::F16, RowType::Bf16] {
        let (gty, bytes): (GgmlType, Vec<u8>) = match ty {
            RowType::F32 => (
                GgmlType::F32,
                vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            // Truncated encodings; the reference decodes them with the GGUF dequantizer.
            RowType::F16 => (
                GgmlType::F16,
                vals.iter()
                    .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                    .collect(),
            ),
            RowType::Bf16 => (
                GgmlType::BF16,
                vals.iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
        };
        let m = Matrix::new(gty, ncols, rows, &bytes).unwrap();
        let mut want = vec![0.0; ids.len() * ncols];
        for (&id, out) in ids.iter().zip(want.chunks_mut(ncols)) {
            m.row(id as usize, out).unwrap();
        }
        let (tb, ib) = (g.up(&bytes), g.up(&ids));
        let mut ob = g.pool.alloc(want.len() * 4, &g.s).unwrap();
        ops::get_rows(&g.k, &mut ob, &tb, ty, rows, ncols, &ib, ids.len(), &g.s).unwrap();
        assert_eq!(g.down(&ob, want.len()), want, "{ty:?} is exact");
    }
    // Out-of-range ids give NaN rows instead of reading outside the table.
    let tb = g.up(&vals);
    let ib = g.up(&[1u32, 50]);
    let mut ob = g.pool.alloc(2 * ncols * 4, &g.s).unwrap();
    ops::get_rows(&g.k, &mut ob, &tb, RowType::F32, rows, ncols, &ib, 2, &g.s).unwrap();
    let got = g.down(&ob, 2 * ncols);
    assert_eq!(&got[..ncols], &vals[ncols..2 * ncols]);
    assert!(got[ncols..].iter().all(|v| v.is_nan()));
}

/// f32 → f16 bits, round to nearest even (normal range only, enough for the test values).
fn f32_to_f16_bits(v: f32) -> u16 {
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

/// Time per launch (µs) and effective bandwidth of each kernel at decode (1 token) and prefill
/// (512 tokens) sizes of qwen4exp.
#[test]
#[ignore = "micro-benchmark"]
fn bench_basic_kernels() {
    let Some(g) = gpu() else { return };
    let d = g.k.device();
    let (t0, t1) = (d.new_event(true).unwrap(), d.new_event(true).unwrap());
    let time = |bytes: usize, f: &mut dyn FnMut()| {
        f();
        const N: usize = 200;
        g.s.record(&t0).unwrap();
        for _ in 0..N {
            f();
        }
        g.s.record(&t1).unwrap();
        t1.synchronize().unwrap();
        let us = t0.elapsed_ms(&t1).unwrap() as f64 * 1e3 / N as f64;
        (us, bytes as f64 / us / 1e3)
    };
    println!("| kernel | tokens | µs | GB/s |\n|---|---:|---:|---:|");
    let rope = Rope {
        n_dims: 64,
        freq_base: 1e7,
        sections: [11, 11, 10, 0],
        interleaved: true,
    };
    for nt in [1usize, 512] {
        let (ne, width, nh, hd, nexp, ff) = (2048, 4 * 2048, 32, 256, 256, 512);
        let x = g.up(&data(nt * width, 1, 1.0));
        let w = g.up(&data(width, 2, 1.0));
        let mut y = g.pool.alloc(nt * width * 4, &g.s).unwrap();
        let row = |name: &str, bytes: usize, f: &mut dyn FnMut()| {
            let (us, gbs) = time(bytes, f);
            println!("| {name} | {nt} | {us:.1} | {gbs:.0} |");
        };
        row(
            "rms_norm (4 streams × 2048)",
            2 * nt * width * 4,
            &mut || {
                ops::rms_norm_f32(&g.k, &mut y, &x, Some((&w, 4)), ne, 4 * nt, 1e-6, &g.s).unwrap()
            },
        );
        let r = g.up(&data(nt * nexp, 3, 5.0));
        row("softmax (256 experts)", 2 * nt * nexp * 4, &mut || {
            ops::softmax_f32(&g.k, &mut y, &r, nexp, nt, &g.s).unwrap()
        });
        let (ga, up) = (
            g.up(&data(nt * 8 * ff, 4, 3.0)),
            g.up(&data(nt * 8 * ff, 5, 1.0)),
        );
        row(
            "swiglu (8 experts × 512)",
            3 * nt * 8 * ff * 4,
            &mut || ops::swiglu_f32(&g.k, &mut y, &ga, &up, nt * 8 * ff, &g.s).unwrap(),
        );
        row("add_assign (4 × 2048)", 3 * nt * width * 4, &mut || {
            ops::add_assign_f32(&g.k, &mut y, &x, nt * width, &g.s).unwrap()
        });
        let mut q = g.up(&data(nt * nh * hd, 6, 1.0));
        let pos: Vec<i32> = (0..nt as i32).flat_map(|p| [p, p, p, 0]).collect();
        let pb = g.up(&pos);
        row(
            "rope (32 heads × 256, 64 rotated)",
            2 * nt * nh * 64 * 4,
            &mut || ops::rope_f32(&g.k, &mut q, &pb, &rope, nh, hd, nt, &g.s).unwrap(),
        );
        let table = g.up(&vec![0u16; 4096 * ne]);
        let ids: Vec<u32> = (0..nt as u32).map(|i| i * 7 % 4096).collect();
        let ib = g.up(&ids);
        row("get_rows bf16 (2048)", nt * ne * 6, &mut || {
            ops::get_rows(&g.k, &mut y, &table, RowType::Bf16, 4096, ne, &ib, nt, &g.s).unwrap()
        });
    }
}

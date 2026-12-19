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
        ("q4_0", Q::Q4_0, G::Q4_0),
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

/// The types with an integer-dot matvec (`MMVQ_TYPES` in cpp/rsycl.cpp): q8_1 activations.
fn integer_dot(g: G) -> bool {
    !matches!(g, G::F32 | G::F16 | G::BF16 | G::IQ1_S)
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
        for (rows, cols, tokens) in [
            (1usize, unit, 1usize),
            (7, unit * 2, 3),
            (65, unit * 9, 2),
            (9, unit * 3, 5),
            (13, unit * 2, 11),
            // one token on long rows: split-K (several sub-groups per row), even and uneven runs
            (3, unit * 64, 1),
            (5, unit * 37, 1),
        ] {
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
            // The quantized types go through the integer-dot matvec (q8_1 activations, like the CUDA
            // backend and llama.cpp): the reference multiplies by the q8_1-rounded activations.
            let xr = if integer_dot(g) && !is_stub() {
                q8_1_values(&x)
            } else {
                x.clone()
            };
            let (mut worst, mut scale) = (0f64, 1e-9f64);
            for t in 0..tokens {
                for r in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|c| deq[r * cols + c] as f64 * xr[t * cols + c] as f64)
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

/// f32 → f16 bits (round to nearest even; flushes values below the normal range to zero), as in
/// crates/rustico-cuda/tests/quant_kernels.rs.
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

/// ggml's `quantize_q8_1` on the host: per 32 values d = amax / 127 (stored as f16),
/// q = round(x / d) half away from zero; the values the integer-dot matvec multiplies (q · f16(d)).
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

fn read_f32(b: &rustico_sycl::DeviceBuf, n: usize) -> Vec<f32> {
    let mut out = vec![0u8; 4 * n];
    b.read(&mut out).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn upload_f32(dev: &SyclDevice, v: &[f32]) -> rustico_sycl::DeviceBuf {
    let b = dev.alloc(4 * v.len().max(1)).unwrap();
    b.write(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        .unwrap();
    b
}

/// The tiled product (all types; odd row and token counts so the edge tiles are exercised) and its
/// per-expert variant on grouped slots, against the dequantized f64 product.
#[test]
fn tiled_products_match_the_reference_for_every_type() {
    if rustico_sycl::is_stub() {
        eprintln!("host stub: the tiled kernels have no stub (D-042), skipped");
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0xfeed_beef_1234_5678);
    for (name, q, g) in cases() {
        let cols = q.block().1.max(32) * 3;
        assert!(rustico_sycl::gemm_ok(q, cols));
        // dense
        let (rows, tokens) = (70usize, 75usize);
        let (w, _, _) = random_weights(name, rows, cols, &mut rng);
        let mut deq = vec![0f32; rows * cols];
        rustico_quant::dequantize(g, &w, &mut deq).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
        let (bw, bx, by) = (
            dev.alloc(w.len() + 8).unwrap(),
            upload_f32(&dev, &x),
            dev.alloc(4 * tokens * rows).unwrap(),
        );
        bw.write(&w).unwrap();
        dev.gemm(q, &bw, &bx, &by, rows, cols, tokens, Some(&tabs))
            .unwrap();
        dev.wait().unwrap();
        let got = read_f32(&by, tokens * rows);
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
        println!("gemm {name}: {:.2e}", worst / scale);
        assert!(worst / scale < 1e-4, "gemm {name}: {}", worst / scale);

        // experts: 5 matrices, 40 slots drawn at random, x row = slot / 2
        let (n_exp, slots, xdiv) = (5usize, 40usize, 2usize);
        let (w, _, _) = random_weights(name, n_exp * rows, cols, &mut rng);
        let mut deq = vec![0f32; n_exp * rows * cols];
        rustico_quant::dequantize(g, &w, &mut deq).unwrap();
        let ids: Vec<u32> = (0..slots)
            .map(|_| (rng.f32().abs() * 1e3) as u32 % 5)
            .collect();
        let x: Vec<f32> = (0..slots.div_ceil(xdiv) * cols)
            .map(|_| rng.f32())
            .collect();
        let (bw, bx, by) = (
            dev.alloc(w.len() + 8).unwrap(),
            upload_f32(&dev, &x),
            dev.alloc(4 * slots * rows).unwrap(),
        );
        bw.write(&w).unwrap();
        let bids = dev.alloc(4 * slots).unwrap();
        bids.write(
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let (perm, offs) = (
            dev.alloc(4 * slots).unwrap(),
            dev.alloc(4 * (n_exp + 1)).unwrap(),
        );
        dev.moe_sort(&bids, &perm, &offs, None, slots, n_exp)
            .unwrap();
        dev.gemm_ids(
            q,
            &bw,
            &bx,
            &by,
            &perm,
            &offs,
            rows,
            cols,
            slots,
            slots,
            xdiv,
            n_exp,
            Some(&tabs),
        )
        .unwrap();
        dev.wait().unwrap();
        let got = read_f32(&by, slots * rows);
        let (mut worst, mut scale) = (0f64, 1e-9f64);
        for s in 0..slots {
            let e = ids[s] as usize;
            for r in 0..rows {
                let want: f64 = (0..cols)
                    .map(|c| {
                        deq[(e * rows + r) * cols + c] as f64 * x[(s / xdiv) * cols + c] as f64
                    })
                    .sum();
                worst = worst.max((got[s * rows + r] as f64 - want).abs());
                scale = scale.max(want.abs());
            }
        }
        println!("gemm_ids {name}: {:.2e}", worst / scale);
        assert!(worst / scale < 1e-4, "gemm_ids {name}: {}", worst / scale);
    }
}

/// With split-K (matrices with few rows), the matvec of 2..15 tokens (the verification pass of
/// speculative decoding) must give every token bit for bit what the one-token matvec gives it, or a
/// greedy run with speculation could pick another token on a near tie.
#[test]
fn split_k_several_tokens_match_one_token_bit_for_bit() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0x0dd5_1ee7_cafe_f00d);
    for (name, q, _) in cases() {
        let unit = q.block().1.max(32);
        // 5 rows (split 16 ways), 37 or 64 blocks (uneven and even runs)
        for (rows, cols) in [(5usize, unit * 37), (3, unit * 64)] {
            let (w, _, _) = random_weights(name, rows, cols, &mut rng);
            let bw = dev.alloc(w.len() + 8).unwrap();
            bw.write(&w).unwrap();
            for tokens in [2usize, 3, 5, 8, 11, 15] {
                let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
                let (bx, by) = (upload_f32(&dev, &x), dev.alloc(4 * tokens * rows).unwrap());
                dev.matvec(q, &bw, &bx, &by, rows, cols, tokens, Some(&tabs))
                    .unwrap();
                let many = read_f32(&by, tokens * rows);
                for t in 0..tokens {
                    let (bx1, by1) = (
                        upload_f32(&dev, &x[t * cols..(t + 1) * cols]),
                        dev.alloc(4 * rows).unwrap(),
                    );
                    dev.matvec(q, &bw, &bx1, &by1, rows, cols, 1, Some(&tabs))
                        .unwrap();
                    let one = read_f32(&by1, rows);
                    for r in 0..rows {
                        assert_eq!(
                            many[t * rows + r].to_bits(),
                            one[r].to_bits(),
                            "{name} {rows}x{cols}, {tokens} tokens, token {t} row {r}: {} vs {}",
                            many[t * rows + r],
                            one[r]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_device_memory_is_reported() {
    if rustico_sycl::is_stub() {
        return;
    }
    for i in 0..rustico_sycl::devices().len() {
        let (total, free) = rustico_sycl::device_memory(i).expect("a known device");
        eprintln!("device {i}: total {total} free {free}");
        assert!(total > 0 && free <= total);
    }
    assert!(rustico_sycl::device_memory(999).is_none());
}

/// Micro-benchmark of the one-token matvec on the model's big matrices (`--ignored`): GB/s of the
/// weights read. `RUSTICO_MV_BENCH=q6_k:248320x2048,…` picks the shapes.
#[test]
#[ignore]
fn matvec_bandwidth() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let spec = std::env::var("RUSTICO_MV_BENCH")
        .unwrap_or_else(|_| "q6_k:248320x2048,q5_k:12288x2048,iq4_xs:12288x2048".into());
    let mut rng = Rng(0x5151_7272_9393_a4a4);
    for item in spec.split(',') {
        let (name, shape) = item.split_once(':').unwrap();
        let (r, c) = shape.split_once('x').unwrap();
        let (rows, cols): (usize, usize) = (r.parse().unwrap(), c.parse().unwrap());
        let (q, _) = cases()
            .into_iter()
            .find(|(n, _, _)| *n == name)
            .map(|(_, q, g)| (q, g))
            .unwrap();
        // one random row repeated: the generator is slow for 400 MB and the speed does not depend
        // on the values
        let (w1, _, _) = random_weights(name, 64, cols, &mut rng);
        let rb = w1.len() / 64;
        let bw = dev.alloc(rows * rb + 8).unwrap();
        let chunk: Vec<u8> = w1.iter().cycle().take(rb * 4096).cloned().collect();
        let mut off = 0;
        while off < rows * rb {
            let n = chunk.len().min(rows * rb - off);
            bw.write_at(off, &chunk[..n]).unwrap();
            off += n;
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let bx = upload_f32(&dev, &x);
        let by = dev.alloc(4 * rows).unwrap();
        for _ in 0..5 {
            dev.matvec(q, &bw, &bx, &by, rows, cols, 1, Some(&tabs))
                .unwrap();
        }
        dev.wait().unwrap();
        // With RUSTICO_SYCL_PROFILE=1 the device timestamps are printed too: small matrices are
        // limited by the host's submission rate in the wall time below.
        rustico_sycl::profile_reset();
        let iters = 50;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dev.matvec(q, &bw, &bx, &by, rows, cols, 1, Some(&tabs))
                .unwrap();
        }
        dev.wait().unwrap();
        let s = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            "{name} {rows}x{cols}: {:.1} us, {:.0} GB/s",
            s * 1e6,
            (rows * rb) as f64 / s / 1e9
        );
        rustico_sycl::print_profile();
    }
}

/// The expert-indexed matvec (slot s: expert ids[s], x row s / xdiv) of every type, against the
/// dequantized f64 product. The quantized types go through the integer-dot form (q8_1
/// activations, as on CUDA): their reference multiplies by the q8_1-rounded activations, with the
/// the same tolerance for every type (see below for the integer rounding of IQ2_* and IQ3_XXS).
/// A slot gives the same bits whatever the number of slots (batch of drafted tokens).
#[test]
fn matvec_ids_matches_the_reference_for_every_type() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0x0e0e_1d5e_77a1_4b2c);
    let n_exp = 3usize;
    for (name, q, g) in cases() {
        let unit = q.block().1.max(32);
        let integer = integer_dot(g);
        // (rows, cols, slots, xdiv): gate/up (one x row per token, several experts) and down
        for (rows, cols, slots, xdiv) in [
            (5usize, unit * 8, 6usize, 2usize),
            (33, unit * 2, 4, 1),
            (7, unit, 9, 3),
        ] {
            let (w, _, _) = random_weights(name, rows * n_exp, cols, &mut rng);
            let mut deq = vec![0f32; rows * n_exp * cols];
            rustico_quant::dequantize(g, &w, &mut deq).unwrap();
            let xrows = slots.div_ceil(xdiv);
            let x: Vec<f32> = (0..xrows * cols).map(|_| rng.f32()).collect();
            let ids: Vec<u32> = (0..slots).map(|s| ((s * 7 + 1) % n_exp) as u32).collect();
            let bw = dev.alloc(w.len() + 8).unwrap();
            bw.write(&w).unwrap();
            let bids = dev.alloc(4 * slots).unwrap();
            bids.write(
                &ids.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
            let (bx, by) = (upload_f32(&dev, &x), dev.alloc(4 * slots * rows).unwrap());
            dev.matvec_ids(
                q,
                &bw,
                &bx,
                &by,
                &bids,
                rows,
                cols,
                slots,
                xdiv,
                Some(&tabs),
            )
            .unwrap();
            let got = read_f32(&by, slots * rows);
            let xr = if integer { q8_1_values(&x) } else { x.clone() };
            let (mut worst, mut scale) = (0f64, 1e-9f64);
            for s in 0..slots {
                let e = ids[s] as usize;
                for r in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|c| {
                            deq[(e * rows + r) * cols + c] as f64 * xr[(s / xdiv) * cols + c] as f64
                        })
                        .sum();
                    worst = worst.max((got[s * rows + r] as f64 - want).abs());
                    scale = scale.max(want.abs());
                }
            }
            // ggml truncates the integer partial sums of IQ2_* and IQ3_XXS (`sumi * ls / 8`): on
            // these short rows that is up to ~3e-5 of the largest output (CUDA, longer rows: 7e-6).
            // A decoding error (grid, sign, scale) is ~1e-1.
            let tol = 1e-4;
            println!(
                "ids {name} {rows}x{cols} slots {slots}/{xdiv}: max relative error {:.2e}",
                worst / scale
            );
            assert!(worst / scale < tol, "{name}: {}", worst / scale);
            // the first slot alone gives the same bits
            let (bx1, by1) = (upload_f32(&dev, &x[..cols]), dev.alloc(4 * rows).unwrap());
            dev.matvec_ids(q, &bw, &bx1, &by1, &bids, rows, cols, 1, 1, Some(&tabs))
                .unwrap();
            let one = read_f32(&by1, rows);
            for r in 0..rows {
                assert_eq!(one[r].to_bits(), got[r].to_bits(), "{name}: slot 0 row {r}");
            }
        }
    }
}

fn upload_u32(dev: &SyclDevice, v: &[u32]) -> rustico_sycl::DeviceBuf {
    let b = dev.alloc(4 * v.len().max(1)).unwrap();
    b.write(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
        .unwrap();
    b
}

/// The expert matvec on slots grouped by expert (`moe_sort` + `matvec_sorted`, each expert read
/// once for up to 8 slots) gives every slot the bits of `matvec_ids`, also with more than 8 slots
/// of one expert and for the gate/up (x row per token) and down (x row per slot) forms.
#[test]
fn sorted_expert_slots_match_matvec_ids_bit_for_bit() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0x5047_7ed0_0bad_c0de);
    let n_exp = 5usize;
    for (name, q, g) in cases() {
        if !integer_dot(g) {
            continue;
        }
        let unit = q.block().1.max(32);
        // (rows, cols, tokens, n_used, xdiv): 8 slots per token; xdiv n_used = gate/up, 1 = down
        for (rows, cols, tokens, xdiv_used) in
            [(5usize, unit * 8, 3usize, true), (33, unit * 2, 15, false)]
        {
            let n_used = 4usize;
            let slots = tokens * n_used;
            let xdiv = if xdiv_used { n_used } else { 1 };
            let (w, _, _) = random_weights(name, rows * n_exp, cols, &mut rng);
            let x: Vec<f32> = (0..slots.div_ceil(xdiv) * cols)
                .map(|_| rng.f32())
                .collect();
            // as the router: distinct experts per token; expert 1 in every token (15 slots: two
            // work-groups of it), the others rotated over the tokens
            let others = [0u32, 2, 3, 4];
            let ids: Vec<u32> = (0..slots)
                .map(|s| {
                    let (t, k) = (s / n_used, s % n_used);
                    if k == 0 { 1 } else { others[(k - 1 + t) % 4] }
                })
                .collect();
            let bw = dev.alloc(w.len() + 8).unwrap();
            bw.write(&w).unwrap();
            let (bids, bx) = (upload_u32(&dev, &ids), upload_f32(&dev, &x));
            let (ya, yb) = (
                dev.alloc(4 * slots * rows).unwrap(),
                dev.alloc(4 * slots * rows).unwrap(),
            );
            dev.matvec_ids(
                q,
                &bw,
                &bx,
                &ya,
                &bids,
                rows,
                cols,
                slots,
                xdiv,
                Some(&tabs),
            )
            .unwrap();
            let (perm, offs) = (
                dev.alloc(4 * slots).unwrap(),
                dev.alloc(4 * (n_exp + 1)).unwrap(),
            );
            let act = dev.alloc(4 * slots.min(n_exp)).unwrap();
            dev.moe_sort(&bids, &perm, &offs, Some(&act), slots, n_exp)
                .unwrap();
            let done = dev
                .matvec_sorted(
                    q,
                    &bw,
                    &bx,
                    &yb,
                    &perm,
                    &offs,
                    &act,
                    rows,
                    cols,
                    slots,
                    xdiv,
                    n_exp,
                    tokens,
                    Some(&tabs),
                )
                .unwrap();
            assert!(done, "{name}: no sorted form");
            let (a, b) = (read_f32(&ya, slots * rows), read_f32(&yb, slots * rows));
            for i in 0..slots * rows {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "{name} {rows}x{cols}: slot {} row {}",
                    i / rows,
                    i % rows
                );
            }
        }
    }
}

/// A block's input shared by several integer-dot matvecs (`keep_q8`: quantized once) gives the
/// same bits as quantizing it for each, also with a matvec of another input in between and with
/// the expert-indexed form; the copy is made once and reused.
#[test]
fn a_kept_input_gives_the_same_bits() {
    if is_stub() {
        eprintln!("host stub: no integer-dot matvec, skipped");
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let tabs_bytes = rustico_quant::iq_buffer::iq_tables();
    let tabs = dev.alloc(tabs_bytes.len()).unwrap();
    tabs.write(&tabs_bytes).unwrap();
    let mut rng = Rng(0x0dd5_eed5_ab12_cd34);
    for (name, q, g) in cases() {
        if !integer_dot(g) {
            continue;
        }
        let (rows, n_exp, tokens, nu) = (40usize, 3usize, 3usize, 2usize);
        let cols = q.block().1.max(32) * 4;
        let (w1, _, _) = random_weights(name, rows, cols, &mut rng);
        let (w2, _, _) = random_weights(name, n_exp * rows, cols, &mut rng);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
        let x2: Vec<f32> = (0..tokens * cols).map(|_| rng.f32()).collect();
        let ids: Vec<u32> = (0..tokens * nu).map(|s| (s % n_exp) as u32).collect();
        let (bw1, bw2, bx, bx2) = (
            dev.alloc(w1.len() + 8).unwrap(),
            dev.alloc(w2.len() + 8).unwrap(),
            upload_f32(&dev, &x),
            upload_f32(&dev, &x2),
        );
        bw1.write(&w1).unwrap();
        bw2.write(&w2).unwrap();
        let bids = dev.alloc(4 * ids.len()).unwrap();
        bids.write(
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let ys: Vec<_> = (0..4)
            .map(|_| dev.alloc(4 * tokens * nu * rows).unwrap())
            .collect();
        let run = |keep: bool| -> Vec<Vec<f32>> {
            if keep {
                dev.keep_q8(&bx, tokens, cols);
            }
            let t = Some(&tabs);
            dev.matvec(q, &bw1, &bx, &ys[0], rows, cols, tokens, t)
                .unwrap();
            dev.matvec(q, &bw1, &bx2, &ys[1], rows, cols, tokens, t)
                .unwrap();
            dev.matvec_ids(q, &bw2, &bx, &ys[2], &bids, rows, cols, tokens * nu, nu, t)
                .unwrap();
            dev.matvec(q, &bw1, &bx, &ys[3], rows, cols, tokens, t)
                .unwrap();
            dev.release_q8();
            dev.wait().unwrap();
            let n = [
                tokens * rows,
                tokens * rows,
                tokens * nu * rows,
                tokens * rows,
            ];
            ys.iter().zip(n).map(|(b, n)| read_f32(b, n)).collect()
        };
        let plain = run(false);
        let (q0, r0) = dev.q8_stats();
        let kept = run(true);
        let (q1, r1) = dev.q8_stats();
        assert_eq!(plain, kept, "{name}: a kept input changes the result");
        assert_eq!(
            (q1 - q0, r1 - r0),
            (2, 2),
            "{name}: quantizations made / reused"
        );
    }
}

/// `Backend::top_k_rows` on the device (per-part kernel + host merge) gives the host `top_k` of
/// every row, ties included.
#[test]
fn device_top_k_matches_the_host() {
    use rustico_backend::Backend;
    if is_stub() {
        return;
    }
    let idx: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let b = rustico_sycl::SyclBackend::new(idx).expect("device");
    let mut rng = Rng(0x0bad_cafe_1234_5678);
    for (rows, cols, k, ties) in [
        (7usize, 248_320usize, 16usize, false),
        (7, 248_320, 16, true),
        (3, 1000, 32, true),
        (2, 20, 16, false),
        (1, 9, 1, true),
    ] {
        let x: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let v = rng.f32() * 20.0 - 10.0;
                if ties { v.round() } else { v }
            })
            .collect();
        let mut xb = b.alloc(x.len()).unwrap();
        b.upload(&x, &mut xb).unwrap();
        let mut out = vec![Vec::new(); rows];
        b.top_k_rows(&xb, rows, cols, k, &mut out).unwrap();
        for (r, o) in out.iter().enumerate() {
            let want = rustico_backend::host::top_k(&x[r * cols..(r + 1) * cols], k);
            assert_eq!(o, &want, "row {r} of {rows} × {cols}, k {k}, ties {ties}");
        }
    }
}

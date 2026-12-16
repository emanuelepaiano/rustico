//! Tests that need a Vulkan GPU: `cargo test --release -p rustico-vulkan -- --ignored --nocapture`
//! (the device: `RUSTICO_VK_DEVICE=<index of examples/info>`, default the discrete Intel one).

use rustico_vulkan::testutil::{Rng, pick, random_weights};

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn smoke_shader_runs() {
    let dev = pick().expect("no GPU");
    println!("on {}", dev.info().name);
    let n = 1000usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let bx = dev.alloc_device(4 * n as u64).unwrap();
    let by = dev.alloc_device(4 * n as u64).unwrap();
    dev.write(&bx, 0, &bytes(&x)).unwrap();
    let p = dev.pipeline("fill", 2, 8, None).unwrap();
    let mut push = (n as u32).to_le_bytes().to_vec();
    push.extend_from_slice(&2.0f32.to_le_bytes());
    p.dispatch(&[&bx, &by], &push, [(n as u32).div_ceil(64), 1, 1])
        .unwrap();
    let mut out = vec![0u8; 4 * n];
    dev.read(&by, 0, &mut out).unwrap();
    for (i, v) in f32s(&out).iter().enumerate() {
        assert_eq!(*v, 2.0 * x[i] + i as f32, "i={i}");
    }
}

fn ggml_type(name: &str) -> rustico_gguf::GgmlType {
    use rustico_gguf::GgmlType as T;
    match name {
        "q8_0" => T::Q8_0,
        "q4_k" => T::Q4_K,
        "q5_k" => T::Q5_K,
        "q6_k" => T::Q6_K,
        "iq4_xs" => T::IQ4_XS,
        "iq2_xxs" => T::IQ2_XXS,
        "iq2_xs" => T::IQ2_XS,
        "iq2_s" => T::IQ2_S,
        "iq3_xxs" => T::IQ3_XXS,
        "iq3_s" => T::IQ3_S,
        "iq1_s" => T::IQ1_S,
        "iq1_m" => T::IQ1_M,
        "bf16" => T::BF16,
        "f32" => T::F32,
        _ => panic!("{name}"),
    }
}

/// Reference: dequantize with rustico-quant, f64 accumulation.
fn reference(name: &str, w: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut deq = vec![0f32; rows * cols];
    rustico_quant::dequantize(ggml_type(name), w, &mut deq).unwrap();
    (0..rows)
        .map(|r| {
            deq[r * cols..][..cols]
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32
        })
        .collect()
}

/// Each matvec shader against the reference; the sizes cover a single block, several rows and
/// widths that are not powers of two.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn matvec_shaders_match_the_reference() {
    let dev = pick().expect("no GPU");
    println!("on {}", dev.info().name);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let tabs = dev
        .alloc_device(4 * rustico_vulkan::tables::WORDS as u64)
        .unwrap();
    dev.write(&tabs, 0, &rustico_vulkan::tables::iq_tables())
        .unwrap();
    for name in [
        "q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs", "bf16", "f32", "iq2_xxs", "iq2_xs", "iq2_s",
        "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
    ] {
        let tabbed = name.starts_with("iq") && name != "iq4_xs";
        let unit = if name == "q8_0" || name == "bf16" || name == "f32" {
            32
        } else {
            256
        };
        for (rows, cols) in [
            (1usize, unit),
            (7, unit * 2),
            (64, unit * 16),
            (513, unit * 3),
            (2048, 2048),
        ] {
            let (w, _, _) = random_weights(name, rows, cols, &mut rng);
            let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
            let want = reference(name, &w, &x, rows, cols);
            let (bw, bx, by) = (
                dev.alloc_device(w.len() as u64).unwrap(),
                dev.alloc_device(4 * cols as u64).unwrap(),
                dev.alloc_device(4 * rows as u64).unwrap(),
            );
            dev.write(&bw, 0, &w).unwrap();
            dev.write(&bx, 0, &bytes(&x)).unwrap();
            let p = dev
                .pipeline(
                    &format!("matvec_{name}"),
                    3 + usize::from(tabbed),
                    8,
                    Some(32),
                )
                .unwrap();
            let mut push = (rows as u32).to_le_bytes().to_vec();
            push.extend_from_slice(&(cols as u32).to_le_bytes());
            if tabbed {
                p.dispatch(&[&bw, &bx, &by, &tabs], &push, [rows as u32, 1, 1])
                    .unwrap();
            } else {
                p.dispatch(&[&bw, &bx, &by], &push, [rows as u32, 1, 1])
                    .unwrap();
            }
            let mut out = vec![0u8; 4 * rows];
            dev.read(&by, 0, &mut out).unwrap();
            let got = f32s(&out);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let err = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
                / scale;
            println!("{name} {rows}×{cols}: max relative error {err:.2e}");
            assert!(err < 2e-4, "{name} {rows}×{cols}: {err}");
        }
    }
}

fn upload(dev: &rustico_vulkan::VkDevice, bytes: &[u8]) -> rustico_vulkan::Buffer {
    let b = dev.alloc_device(bytes.len() as u64).unwrap();
    dev.write(&b, 0, bytes).unwrap();
    b
}

fn download(dev: &rustico_vulkan::VkDevice, b: &rustico_vulkan::Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0u8; 4 * n];
    dev.read(b, 0, &mut out).unwrap();
    f32s(&out)
}

fn push(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn assert_close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let err = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs() / (1.0 + b.abs())));
    println!("{name}: max error {err:.2e}");
    if err >= tol {
        let bad: Vec<usize> = (0..got.len())
            .filter(|&i| (got[i] - want[i]).abs() / (1.0 + want[i].abs()) >= tol)
            .take(8)
            .collect();
        println!(
            "bad at {bad:?}: got {:?} want {:?}",
            bad.iter().map(|&i| got[i]).collect::<Vec<_>>(),
            bad.iter().map(|&i| want[i]).collect::<Vec<_>>()
        );
    }
    assert!(err < tol, "{name}: {err}");
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn base_kernels_match_f64_references() {
    let dev = pick().expect("no GPU");
    println!("on {}", dev.info().name);
    let mut rng = Rng(7);
    // rms_norm: with a weight shared by groups of rows, and without.
    for (rows, cols, w_rows) in [
        (3usize, 100usize, 0u32),
        (6, 2048, 3),
        (1, 4096, 1),
        (5, 17, 5),
    ] {
        let x: Vec<f32> = (0..rows * cols).map(|_| rng.f32() * 3.0).collect();
        let w: Vec<f32> = (0..(w_rows.max(1) as usize) * cols)
            .map(|_| rng.f32() + 1.5)
            .collect();
        let eps = 1e-6f32;
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let xr = &x[r * cols..][..cols];
                let ms = xr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / cols as f64;
                let s = 1.0 / (ms + eps as f64).sqrt();
                let wr = (w_rows != 0).then(|| &w[(r % w_rows as usize) * cols..][..cols]);
                (0..cols).map(move |c| (xr[c] as f64 * s * wr.map_or(1.0, |w| w[c] as f64)) as f32)
            })
            .collect();
        let (bx, bw, by) = (
            upload(&dev, &bytes(&x)),
            upload(&dev, &bytes(&w)),
            dev.alloc_device(4 * (rows * cols) as u64).unwrap(),
        );
        let mut pc = push(&[w_rows, cols as u32]);
        pc.extend_from_slice(&eps.to_le_bytes());
        dev.pipeline("rms_norm", 3, 12, None)
            .unwrap()
            .dispatch(&[&bx, &bw, &by], &pc, [rows as u32, 1, 1])
            .unwrap();
        assert_close(
            &format!("rms_norm {rows}x{cols} w{w_rows}"),
            &download(&dev, &by, rows * cols),
            &want,
            1e-5,
        );
    }
    // softmax
    for (rows, cols) in [(1usize, 5usize), (4, 1000), (2, 32768)] {
        let x: Vec<f32> = (0..rows * cols).map(|_| rng.f32() * 8.0).collect();
        let want: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let xr = &x[r * cols..][..cols];
                let m = xr.iter().fold(f32::MIN, |a, b| a.max(*b)) as f64;
                let e: Vec<f64> = xr.iter().map(|v| (*v as f64 - m).exp()).collect();
                let s: f64 = e.iter().sum();
                e.into_iter().map(move |v| (v / s) as f32)
            })
            .collect();
        let (bx, by) = (
            upload(&dev, &bytes(&x)),
            dev.alloc_device(4 * (rows * cols) as u64).unwrap(),
        );
        dev.pipeline("softmax", 2, 4, None)
            .unwrap()
            .dispatch(&[&bx, &by], &push(&[cols as u32]), [rows as u32, 1, 1])
            .unwrap();
        assert_close(
            &format!("softmax {rows}x{cols}"),
            &download(&dev, &by, rows * cols),
            &want,
            1e-5,
        );
    }
    // swiglu and add_assign
    let n = 10_007usize;
    let g: Vec<f32> = (0..n).map(|_| rng.f32() * 6.0).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
    let want: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| (*g as f64 / (1.0 + (-*g as f64).exp()) * *u as f64) as f32)
        .collect();
    let (bg, bu, bo) = (
        upload(&dev, &bytes(&g)),
        upload(&dev, &bytes(&u)),
        dev.alloc_device(4 * n as u64).unwrap(),
    );
    dev.pipeline("swiglu", 3, 4, None)
        .unwrap()
        .dispatch(
            &[&bg, &bu, &bo],
            &push(&[n as u32]),
            [(n as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
    assert_close("swiglu", &download(&dev, &bo, n), &want, 1e-5);
    let want: Vec<f32> = g.iter().zip(&u).map(|(a, b)| a + b).collect();
    dev.pipeline("add_assign", 2, 4, None)
        .unwrap()
        .dispatch(
            &[&bg, &bu],
            &push(&[n as u32]),
            [(n as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
    assert_close("add_assign", &download(&dev, &bg, n), &want, 1e-7);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn rope_matches_the_reference_for_neox_and_mrope() {
    let dev = pick().expect("no GPU");
    let mut rng = Rng(11);
    let (tokens, heads, hd, nd) = (5usize, 3usize, 64usize, 32usize);
    let theta_scale = 10000f32.powf(-2.0 / nd as f32);
    let pos: Vec<i32> = (0..tokens * 4).map(|i| (i * 3 % 17) as i32).collect();
    for (sections, interleaved) in [([0u32; 4], 0u32), ([11, 11, 10, 0], 1), ([8, 4, 4, 0], 0)] {
        let x: Vec<f32> = (0..tokens * heads * hd).map(|_| rng.f32()).collect();
        // Reference in f32 with the same recurrence for theta.
        let mut want = x.clone();
        let half = nd / 2;
        let sect: u32 = sections.iter().sum();
        for th in 0..tokens * heads {
            let t = th / heads;
            for i in 0..half {
                let k = if sect == 0 {
                    0
                } else {
                    let sector = i as u32 % sect;
                    if interleaved != 0 {
                        if sector % 3 == 1 && sector < 3 * sections[1] {
                            1
                        } else if sector % 3 == 2 && sector < 3 * sections[2] {
                            2
                        } else if sector % 3 == 0 && sector < 3 * sections[0] {
                            0
                        } else {
                            3
                        }
                    } else if sector < sections[0] {
                        0
                    } else if sector < sections[0] + sections[1] {
                        1
                    } else if sector < sections[0] + sections[1] + sections[2] {
                        2
                    } else {
                        3
                    }
                };
                let mut theta = pos[4 * t + k] as f32;
                for _ in 0..i {
                    theta *= theta_scale;
                }
                let (s, c) = theta.sin_cos();
                let o = th * hd;
                let (x0, x1) = (x[o + i], x[o + i + half]);
                want[o + i] = x0 * c - x1 * s;
                want[o + i + half] = x0 * s + x1 * c;
            }
        }
        let bx = upload(&dev, &bytes(&x));
        let bp = upload(
            &dev,
            &pos.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<_>>(),
        );
        let mut pc = push(&[tokens as u32, heads as u32, hd as u32, nd as u32]);
        pc.extend_from_slice(&theta_scale.to_le_bytes());
        pc.extend_from_slice(&push(&[
            sections[0],
            sections[1],
            sections[2],
            sections[3],
            interleaved,
        ]));
        let total = (tokens * heads * half) as u32;
        dev.pipeline("rope", 2, 40, None)
            .unwrap()
            .dispatch(&[&bx, &bp], &pc, [total.div_ceil(256), 1, 1])
            .unwrap();
        // GPU sin/cos are not correctly rounded: the tolerance covers a few ulps of large angles.
        assert_close(
            &format!("rope {sections:?} interleaved {interleaved}"),
            &download(&dev, &bx, x.len()),
            &want,
            2e-4,
        );
    }
}

/// The dequantization shaders of the GEMM path against `rustico_quant::dequantize`: exact.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn dequant_shaders_match_the_reference() {
    let dev = pick().expect("no GPU");
    let mut rng = Rng(77);
    let tabs = dev
        .alloc_device(4 * rustico_vulkan::tables::WORDS as u64)
        .unwrap();
    dev.write(&tabs, 0, &rustico_vulkan::tables::iq_tables())
        .unwrap();
    for name in [
        "f32", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs", "iq2_xxs", "iq2_xs", "iq2_s",
        "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
    ] {
        let unit = if name == "q8_0" || name == "bf16" || name == "f32" {
            32
        } else {
            256
        };
        let (rows, cols) = (37usize, unit * 3);
        let (w, _, _) = random_weights(name, rows, cols, &mut rng);
        let mut want = vec![0f32; rows * cols];
        rustico_quant::dequantize(ggml_type(name), &w, &mut want).unwrap();
        let (bw, bo) = (
            dev.alloc_device(w.len() as u64 + 8).unwrap(),
            dev.alloc_device(4 * (rows * cols) as u64).unwrap(),
        );
        dev.write(&bw, 0, &w).unwrap();
        let pairs = (rows * cols / 2) as u32;
        let mut push = pairs.to_le_bytes().to_vec();
        push.extend_from_slice(&0u32.to_le_bytes());
        dev.pipeline(&format!("dequant_{name}"), 3, 8, Some(32))
            .unwrap()
            .dispatch(&[&bw, &bo, &tabs], &push, [pairs.div_ceil(256), 1, 1])
            .unwrap();
        let mut out = vec![0u8; 4 * rows * cols];
        dev.read(&bo, 0, &mut out).unwrap();
        let got = f32s(&out);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        println!("dequant {name}: max error {err:.2e}");
        assert!(err < 1e-6, "{name}: {err}");
    }
}

/// The tiled GEMM against the matvec reference applied per token (partial tiles in both
/// dimensions: 70 tokens, rows not a multiple of 64).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn gemm_shaders_match_the_reference() {
    let dev = pick().expect("no GPU");
    let mut rng = Rng(99);
    let tabs = dev
        .alloc_device(4 * rustico_vulkan::tables::WORDS as u64)
        .unwrap();
    dev.write(&tabs, 0, &rustico_vulkan::tables::iq_tables())
        .unwrap();
    let n = 70usize;
    for name in [
        "f32", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs", "iq2_xxs", "iq2_xs", "iq2_s",
        "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
    ] {
        let unit = if matches!(name, "q8_0" | "bf16" | "f32") {
            32
        } else {
            256
        };
        let (rows, cols) = (100usize, unit * 4);
        let (w, _, _) = random_weights(name, rows, cols, &mut rng);
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32()).collect();
        let mut want = Vec::new();
        for t in 0..n {
            want.extend(reference(
                name,
                &w,
                &x[t * cols..(t + 1) * cols],
                rows,
                cols,
            ));
        }
        let (bw, bx, by) = (
            dev.alloc_device(w.len() as u64 + 8).unwrap(),
            dev.alloc_device(4 * (n * cols) as u64).unwrap(),
            dev.alloc_device(4 * (n * rows) as u64).unwrap(),
        );
        dev.write(&bw, 0, &w).unwrap();
        dev.write(&bx, 0, &bytes(&x)).unwrap();
        let mut push = (rows as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(cols as u32).to_le_bytes());
        push.extend_from_slice(&(n as u32).to_le_bytes());
        dev.pipeline(&format!("gemm_{name}"), 4, 12, Some(32))
            .unwrap()
            .dispatch(
                &[&bw, &bx, &by, &tabs],
                &push,
                [(rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1],
            )
            .unwrap();
        let mut out = vec![0u8; 4 * n * rows];
        dev.read(&by, 0, &mut out).unwrap();
        let got = f32s(&out);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        println!("gemm {name}: max error {err:.2e}");
        assert!(err < 1e-4, "{name}: {err}");
    }
}

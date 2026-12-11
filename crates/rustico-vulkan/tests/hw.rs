//! Tests that need a Vulkan GPU: `cargo test --release -p rustico-vulkan -- --ignored --nocapture`
//! (the device: `RUSTICO_VK_DEVICE=<index of examples/info>`, default the discrete Intel one).

use rustico_vulkan::testutil::{Rng, pick, random_q8_0};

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

/// Reference: dequantize with rustico-quant, f64 accumulation.
fn reference(w: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut deq = vec![0f32; rows * cols];
    rustico_quant::dequantize(rustico_gguf_type(), w, &mut deq).unwrap();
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

fn rustico_gguf_type() -> rustico_gguf::GgmlType {
    rustico_gguf::GgmlType::Q8_0
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn matvec_q8_0_matches_the_reference() {
    let dev = pick().expect("no GPU");
    println!("on {}", dev.info().name);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (rows, cols) in [
        (1usize, 32usize),
        (7, 64),
        (64, 4096),
        (2048, 2048),
        (513, 800),
    ] {
        let w = random_q8_0(rows, cols, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let want = reference(&w, &x, rows, cols);
        let (bw, bx, by) = (
            dev.alloc_device(w.len() as u64).unwrap(),
            dev.alloc_device(4 * cols as u64).unwrap(),
            dev.alloc_device(4 * rows as u64).unwrap(),
        );
        dev.write(&bw, 0, &w).unwrap();
        dev.write(&bx, 0, &bytes(&x)).unwrap();
        let p = dev.pipeline("matvec_q8_0", 3, 8, Some(32)).unwrap();
        let mut push = (rows as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&(cols as u32).to_le_bytes());
        p.dispatch(&[&bw, &bx, &by], &push, [rows as u32, 1, 1])
            .unwrap();
        let mut out = vec![0u8; 4 * rows];
        dev.read(&by, 0, &mut out).unwrap();
        let got = f32s(&out);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        println!("{rows}×{cols}: max relative error {err:.2e}");
        assert!(err < 1e-4, "{rows}×{cols}: {err}");
    }
}

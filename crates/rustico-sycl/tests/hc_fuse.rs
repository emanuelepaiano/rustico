//! `hc_combine_mix` (the fused combine + mixer norm + q8_1, and the fused low-rank step) against the
//! separate `hc_combine` and `hc_mix` commands, bit for bit, for several token counts and for the
//! matrix types that take the fused path. With the host stub the block kernels are not available (D-042):
//! the test skips.
use rustico_backend::blocks::{HcDims, HcMixViews};
use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgmlType as G;
use rustico_sycl::{SyclBackend, is_stub};
use rustico_vulkan::testutil::{Rng, random_weights};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run(name: &str, g: G) {
    let b = SyclBackend::new(0).expect("device 0");
    let d = HcDims {
        n_embd: 128,
        count: 4,
        low_rank: 256,
        eps: 1e-6,
    };
    let (ne, width, lr) = (d.n_embd, d.width(), d.low_rank);
    let mut rng = Rng(0x00c0_ffee_1234_5678);
    // down: (low_rank + count) rows of `width` columns; up: `width` rows of `low_rank` columns
    let (down, _, _) = random_weights(name, lr + d.count, width, &mut rng);
    let (up, _, _) = random_weights(name, width, lr, &mut rng);
    let norm: Vec<f32> = (0..width).map(|_| 0.5 + rng.f32().abs()).collect();
    let nb = f32_bytes(&norm);
    let views = HcMixViews {
        norm: QTensor::new("norm", G::F32, [width, 1, 1], &nb).unwrap(),
        down: QTensor::new("down", g, [width, lr + d.count, 1], &down).unwrap(),
        up: QTensor::new("up", g, [lr, width, 1], &up).unwrap(),
    };
    let mix = b.prepare_hc_mix(&d, &views).unwrap();
    for n in [1usize, 2, 3, 5, 8] {
        let res0: Vec<f32> = (0..n * width).map(|_| 3.0 * rng.f32()).collect();
        let out: Vec<f32> = (0..n * ne).map(|_| 2.0 * rng.f32()).collect();
        let inj0: Vec<f32> = (0..n * d.count).map(|_| 2.0 * rng.f32()).collect();
        let mut got = Vec::new();
        for fused in [false, true] {
            let (mut res, mut o, mut inj, mut x) = (
                b.alloc(n * width).unwrap(),
                b.alloc(n * ne).unwrap(),
                b.alloc(n * d.count).unwrap(),
                b.alloc(n * ne).unwrap(),
            );
            b.upload(&res0, &mut res).unwrap();
            b.upload(&out, &mut o).unwrap();
            b.upload(&inj0, &mut inj).unwrap();
            if fused {
                b.hc_combine_mix(&d, &mix, &mut res, &o, &mut inj, &mut x, n)
                    .unwrap();
            } else {
                b.hc_combine(&d, &mut res, &o, &inj, n).unwrap();
                b.hc_mix(&d, &mix, &res, &mut x, Some(&mut inj), n).unwrap();
            }
            let (mut r, mut i, mut y) = (
                vec![0f32; n * width],
                vec![0f32; n * d.count],
                vec![0f32; n * ne],
            );
            b.download(&res, &mut r).unwrap();
            b.download(&inj, &mut i).unwrap();
            b.download(&x, &mut y).unwrap();
            got.push((r, i, y));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got[0].0), bits(&got[1].0), "{name} n={n}: residual");
        assert_eq!(bits(&got[0].1), bits(&got[1].1), "{name} n={n}: inject");
        assert_eq!(
            bits(&got[0].2),
            bits(&got[1].2),
            "{name} n={n}: mixer output"
        );
    }
}

#[test]
fn the_fused_hyper_connection_step_equals_the_separate_commands() {
    if is_stub() {
        eprintln!("host stub: skipped");
        return;
    }
    for (name, g) in [("q8_0", G::Q8_0), ("q5_k", G::Q5_K), ("q4_k", G::Q4_K)] {
        run(name, g);
    }
}

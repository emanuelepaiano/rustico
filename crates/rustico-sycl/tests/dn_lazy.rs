//! Verifies that `SyclBackend`'s lazy-commit DeltaNet replay (`S0.4`, no per-token 2 MB SSM
//! snapshots) matches sequential execution **bit-for-bit** across:
//! 1. partial accept (`delta_net_restore(m)` + next captured verify pass);
//! 2. full accept (`delta_net_capture(false)` commit + next plain decode pass);
//! 3. `save_delta_net` / `copy_delta_net` while tokens are lazily pending.
//!
//! Skips on the host stub (D-042).
use rustico_backend::blocks::{DeltaNetDims, DeltaNetViews};
use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgmlType as G;
use rustico_sycl::{SyclBackend, is_stub};
use rustico_vulkan::testutil::Rng;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn delta_net_lazy_replay_matches_sequential_bit_for_bit() {
    if is_stub() {
        return;
    }
    let dev: usize = std::env::var("RUSTICO_SYCL_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let b = SyclBackend::new(dev).expect("sycl device");

    let ne = 64usize;
    let d = DeltaNetDims {
        n_k_heads: 2,
        n_v_heads: 4,
        head_dim: 32,
        conv_kernel: 4,
        eps: 1e-6,
    };
    let (ch, vd, nv) = (d.conv_channels(), d.v_dim(), d.n_v_heads);
    let stride = ch + vd;
    let mut rng = Rng(0x00de_17a0_51a7_e004);
    let mut rand =
        |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.f32() * scale).collect() };

    let qkvz_v = rand(stride * ne, 0.2);
    let ba_v = rand(2 * nv * ne, 0.2);
    let conv1d_v = rand(ch * d.conv_kernel, 0.3);
    let dt_bias_v = rand(nv, 0.5);
    let a_v: Vec<f32> = rand(nv, 0.5).into_iter().map(|x| -0.1 - x.abs()).collect();
    let norm_v: Vec<f32> = rand(d.head_dim, 1.0)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect();
    let out_v = rand(ne * vd, 0.2);

    let (qkvz_b, ba_b, conv_b, dt_b, a_b, norm_b, out_b) = (
        f32_bytes(&qkvz_v),
        f32_bytes(&ba_v),
        f32_bytes(&conv1d_v),
        f32_bytes(&dt_bias_v),
        f32_bytes(&a_v),
        f32_bytes(&norm_v),
        f32_bytes(&out_v),
    );
    let views = DeltaNetViews {
        qkvz: QTensor::new("qkvz", G::F32, [ne, stride, 1], &qkvz_b).unwrap(),
        beta_alpha: QTensor::new("ba", G::F32, [ne, 2 * nv, 1], &ba_b).unwrap(),
        conv1d: QTensor::new("conv1d", G::F32, [d.conv_kernel, ch, 1], &conv_b).unwrap(),
        dt_bias: QTensor::new("dt_bias", G::F32, [nv, 1, 1], &dt_b).unwrap(),
        a: QTensor::new("a", G::F32, [nv, 1, 1], &a_b).unwrap(),
        norm: QTensor::new("norm", G::F32, [d.head_dim, 1, 1], &norm_b).unwrap(),
        out: QTensor::new("out", G::F32, [vd, ne, 1], &out_b).unwrap(),
    };
    let w = b.prepare_delta_net(&d, &views).unwrap();

    // Sequence of committed inputs:
    //   step 0: plain prefill (3 tokens)
    //   step 1: verify 5 tokens, keep 2 (m = 1 -> restore(1), leaving 2 pending)
    //   step 2: verify 4 tokens immediately (replays 2 pending + verifies 4), keep all 4 (commit)
    //   step 3: plain decode 2 tokens (replays 4 pending + decodes 2)
    //   step 4: verify 3 tokens, keep 1 (m = 0 -> restore(0)), then checkpoint (`save_delta_net`)
    let pre = rand(3 * ne, 0.5);
    let v1_all = rand(5 * ne, 0.5);
    let v2_all = rand(4 * ne, 0.5);
    let dec = rand(2 * ne, 0.5);
    let v3_all = rand(3 * ne, 0.5);

    let mut committed = Vec::new();
    committed.extend_from_slice(&pre);
    committed.extend_from_slice(&v1_all[..2 * ne]);
    committed.extend_from_slice(&v2_all);
    committed.extend_from_slice(&dec);
    committed.extend_from_slice(&v3_all[..ne]);
    let total_tok = committed.len() / ne;

    // Reference: plain sequential 1-by-1 without capture.
    let mut st_ref = b.new_delta_net_state(&d).unwrap();
    let mut x1 = b.alloc(ne).unwrap();
    let mut y1 = b.alloc(ne).unwrap();
    let mut ref_outs = Vec::with_capacity(total_tok * ne);
    for t in 0..total_tok {
        b.upload(&committed[t * ne..(t + 1) * ne], &mut x1).unwrap();
        b.delta_net(&d, &w, &x1, &mut st_ref, &mut y1, 1).unwrap();
        let mut out = vec![0f32; ne];
        b.download(&y1, &mut out).unwrap();
        ref_outs.extend_from_slice(&out);
    }
    let ref_saved = b.save_delta_net(&st_ref).unwrap();

    // Speculative lazy-replay path.
    let mut st = b.new_delta_net_state(&d).unwrap();
    let run_step = |st: &mut _, xs: &[f32], n: usize| -> Vec<f32> {
        let mut xb = b.alloc(n * ne).unwrap();
        let mut yb = b.alloc(n * ne).unwrap();
        b.upload(xs, &mut xb).unwrap();
        b.delta_net(&d, &w, &xb, st, &mut yb, n).unwrap();
        let mut out = vec![0f32; n * ne];
        b.download(&yb, &mut out).unwrap();
        out
    };

    let mut got_outs = Vec::with_capacity(total_tok * ne);
    // step 0: plain prefill (3 tokens)
    got_outs.extend_from_slice(&run_step(&mut st, &pre, 3));

    // step 1: verify 5 tokens, partial accept m = 1 (keep 2 tokens)
    b.delta_net_capture(&mut st, true).unwrap();
    let o1 = run_step(&mut st, &v1_all, 5);
    got_outs.extend_from_slice(&o1[..2 * ne]);
    assert!(b.delta_net_restore(&mut st, 1).unwrap());
    b.delta_net_capture(&mut st, false).unwrap();

    // step 2: consecutive verify 4 tokens (replays 2 pending), full accept (commit)
    b.delta_net_capture(&mut st, true).unwrap();
    let o2 = run_step(&mut st, &v2_all, 4);
    got_outs.extend_from_slice(&o2);
    b.delta_net_capture(&mut st, false).unwrap();

    // step 3: plain decode 2 tokens (replays 4 pending + decodes 2)
    got_outs.extend_from_slice(&run_step(&mut st, &dec, 2));

    // step 4: verify 3 tokens, keep 1 (m = 0), then save_delta_net and copy_delta_net while pending
    b.delta_net_capture(&mut st, true).unwrap();
    let o3 = run_step(&mut st, &v3_all, 3);
    got_outs.extend_from_slice(&o3[..ne]);
    assert!(b.delta_net_restore(&mut st, 0).unwrap());
    b.delta_net_capture(&mut st, false).unwrap();

    let mut st_copy = b.new_delta_net_state(&d).unwrap();
    b.copy_delta_net(&mut st_copy, &st).unwrap();
    let got_saved = b.save_delta_net(&st).unwrap();
    let copy_saved = b.save_delta_net(&st_copy).unwrap();

    // Bit-for-bit equality on every single committed output float and saved state float!
    assert_eq!(got_outs.len(), ref_outs.len());
    for (i, (&g, &r)) in got_outs.iter().zip(&ref_outs).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "output mismatch at float {i}: got {g} vs ref {r}"
        );
    }
    assert_eq!(got_saved.len(), ref_saved.len());
    for (i, (&g, &r)) in got_saved.iter().zip(&ref_saved).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "saved state mismatch at float {i}: got {g} vs ref {r}"
        );
    }
    assert_eq!(
        copy_saved.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        ref_saved.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

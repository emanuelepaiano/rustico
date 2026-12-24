use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, QsaDims, QsaViews, Rope,
};
use rustico_backend::{Backend, QTensor};
use rustico_gguf::GgmlType as G;
use rustico_vulkan::VulkanBackend;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32() * scale).collect()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The device named by `RUSTICO_VK_DEVICE`, else the first discrete one; `None` skips the test.
fn backend() -> Option<VulkanBackend> {
    let index = match std::env::var("RUSTICO_VK_DEVICE") {
        Ok(v) => v.parse().ok(),
        Err(_) => rustico_vulkan::enumerate()
            .ok()?
            .iter()
            .find(|d| d.discrete)
            .map(|d| d.index),
    };
    let b = index.map(|i| VulkanBackend::new(i).expect("vulkan device"));
    if b.is_none() {
        eprintln!("no discrete Vulkan device: skipped");
    }
    b
}

#[test]
fn delta_net_replay_matches_sequential_bit_for_bit() {
    let Some(b) = backend() else { return };
    assert!(b.snapshots_supported());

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

    let qkvz_v = rng.vec(stride * ne, 0.2);
    let ba_v = rng.vec(2 * nv * ne, 0.2);
    let conv1d_v = rng.vec(ch * d.conv_kernel, 0.3);
    let dt_bias_v = rng.vec(nv, 0.5);
    let a_v: Vec<f32> = rng
        .vec(nv, 0.5)
        .into_iter()
        .map(|x| -0.1 - x.abs())
        .collect();
    let norm_v: Vec<f32> = rng
        .vec(d.head_dim, 1.0)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect();
    let out_v = rng.vec(ne * vd, 0.2);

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

    //   step 0: plain prefill (3 tokens)
    //   step 1: verify 5 tokens, keep 2
    //   step 2: verify 4 tokens, keep all
    //   step 3: plain decode of 2 tokens
    //   step 4: verify 3 tokens, keep 1, then copy_delta_net and save_delta_net
    let pre = rng.vec(3 * ne, 0.5);
    let v1_all = rng.vec(5 * ne, 0.5);
    let v2_all = rng.vec(4 * ne, 0.5);
    let dec = rng.vec(2 * ne, 0.5);
    let v3_all = rng.vec(3 * ne, 0.5);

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

    // Speculative path.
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
    got_outs.extend_from_slice(&run_step(&mut st, &pre, 3));

    b.delta_net_capture(&mut st, true).unwrap();
    let o1 = run_step(&mut st, &v1_all, 5);
    got_outs.extend_from_slice(&o1[..2 * ne]);
    assert!(b.delta_net_restore(&mut st, 1).unwrap());
    b.delta_net_capture(&mut st, false).unwrap();

    b.delta_net_capture(&mut st, true).unwrap();
    let o2 = run_step(&mut st, &v2_all, 4);
    got_outs.extend_from_slice(&o2);
    b.delta_net_capture(&mut st, false).unwrap();

    got_outs.extend_from_slice(&run_step(&mut st, &dec, 2));

    b.delta_net_capture(&mut st, true).unwrap();
    let o3 = run_step(&mut st, &v3_all, 3);
    got_outs.extend_from_slice(&o3[..ne]);
    assert!(b.delta_net_restore(&mut st, 0).unwrap());
    b.delta_net_capture(&mut st, false).unwrap();

    let mut st_copy = b.new_delta_net_state(&d).unwrap();
    b.copy_delta_net(&mut st_copy, &st).unwrap();
    let got_saved = b.save_delta_net(&st).unwrap();
    let copy_saved = b.save_delta_net(&st_copy).unwrap();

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

#[test]
fn engram_capture_and_restore_matches_sequential() {
    let Some(b) = backend() else { return };
    let table_rows = 128usize;
    let p = EngramParams {
        n_embd: 32,
        count: 2,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 16,
        conv_kernel: 4,
        eps: 1e-6,
        eos: 0,
        multipliers: vec![3, 5, 7, 11],
        offsets: vec![0, 32, 64, 96],
        vocab_sizes: vec![31, 31, 31, 31],
    };
    let width = p.width();
    let emb_dim = p.n_heads() * p.head_dim;
    let mut rng = Rng(0x00e9_6a01_cafe_babe);

    let table_v = rng.vec(table_rows * p.head_dim, 0.3);
    let key_v = rng.vec(width * emb_dim, 0.2);
    let val_v = rng.vec(p.n_embd * emb_dim, 0.2);
    let nk_v = rng
        .vec(width, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let nq_v = rng
        .vec(width, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let nc_v = rng
        .vec(width, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let conv_v = rng.vec(width * p.conv_kernel, 0.2);

    let (table_b, key_b, val_b, nk_b, nq_b, nc_b, conv_b) = (
        f32_bytes(&table_v),
        f32_bytes(&key_v),
        f32_bytes(&val_v),
        f32_bytes(&nk_v),
        f32_bytes(&nq_v),
        f32_bytes(&nc_v),
        f32_bytes(&conv_v),
    );
    let views = EngramViews {
        table: QTensor::new("table", G::F32, [p.head_dim, table_rows, 1], &table_b).unwrap(),
        key: QTensor::new("key", G::F32, [emb_dim, width, 1], &key_b).unwrap(),
        value: QTensor::new("val", G::F32, [emb_dim, p.n_embd, 1], &val_b).unwrap(),
        norm_key: QTensor::new("nk", G::F32, [width, 1, 1], &nk_b).unwrap(),
        norm_query: QTensor::new("nq", G::F32, [width, 1, 1], &nq_b).unwrap(),
        norm_conv: QTensor::new("nc", G::F32, [width, 1, 1], &nc_b).unwrap(),
        conv1d: QTensor::new("conv", G::F32, [p.conv_kernel, width, 1], &conv_b).unwrap(),
    };
    let w = b.prepare_engram(&p, &views).unwrap();

    let pre_toks = [11u32, 22, 33];
    let ver_toks = [44u32, 55, 66, 77]; // keep first 2 (j = 1)
    let tail_toks = [88u32, 99];
    let pre_res = rng.vec(pre_toks.len() * width, 0.4);
    let ver_res = rng.vec(ver_toks.len() * width, 0.4);
    let tail_res = rng.vec(tail_toks.len() * width, 0.4);

    // Reference: pre + ver[..2] + tail.
    let mut ref_toks = Vec::new();
    ref_toks.extend_from_slice(&pre_toks);
    ref_toks.extend_from_slice(&ver_toks[..2]);
    ref_toks.extend_from_slice(&tail_toks);
    let mut ref_in = Vec::new();
    ref_in.extend_from_slice(&pre_res);
    ref_in.extend_from_slice(&ver_res[..2 * width]);
    ref_in.extend_from_slice(&tail_res);
    let mut st_ref = b.new_engram_state(&p).unwrap();
    let mut rbuf = b.alloc(ref_in.len()).unwrap();
    b.upload(&ref_in, &mut rbuf).unwrap();
    b.engram(&p, &w, &ref_toks, &mut st_ref, &mut rbuf).unwrap();
    let mut ref_out = vec![0f32; ref_in.len()];
    b.download(&rbuf, &mut ref_out).unwrap();
    let ref_mark = b.save_engram(&st_ref).unwrap();

    // Capture + restore path.
    let mut st = b.new_engram_state(&p).unwrap();
    let run = |st: &mut _, toks: &[u32], res_in: &[f32]| -> Vec<f32> {
        let mut buf = b.alloc(res_in.len()).unwrap();
        b.upload(res_in, &mut buf).unwrap();
        b.engram(&p, &w, toks, st, &mut buf).unwrap();
        let mut out = vec![0f32; res_in.len()];
        b.download(&buf, &mut out).unwrap();
        out
    };
    let mut got_out = Vec::new();
    got_out.extend_from_slice(&run(&mut st, &pre_toks, &pre_res));
    b.engram_capture(&mut st, true).unwrap();
    let vo = run(&mut st, &ver_toks, &ver_res);
    got_out.extend_from_slice(&vo[..2 * width]);
    assert!(b.engram_restore(&mut st, 1).unwrap());
    b.engram_capture(&mut st, false).unwrap();
    got_out.extend_from_slice(&run(&mut st, &tail_toks, &tail_res));
    let got_mark = b.save_engram(&st).unwrap();

    assert_eq!(got_mark, ref_mark);
    for (i, (&g, &r)) in got_out.iter().zip(&ref_out).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "engram output mismatch at float {i}: got {g} vs ref {r}"
        );
    }
}

#[test]
fn truncate_attention_across_block_boundary() {
    let Some(b) = backend() else { return };
    let ne = 64usize;
    let d = QsaDims {
        n_head: 2,
        n_head_kv: 1,
        head_dim: 32,
        idx_n_head: 2,
        idx_head_dim: 32,
        kpool: 8,
        top_k: 16,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32,
            freq_base: 10_000.0,
            sections: [0, 0, 0, 0],
            interleaved: false,
        },
    };
    let mut rng = Rng(0x00a7_7e01_1234_5678);
    let q_v = rng.vec(2 * d.q_dim() * ne, 0.2);
    let k_v = rng.vec(d.kv_dim() * ne, 0.2);
    let v_v = rng.vec(d.kv_dim() * ne, 0.2);
    let o_v = rng.vec(ne * d.q_dim(), 0.2);
    let iq_v = rng.vec(d.idx_n_head * d.idx_head_dim * ne, 0.2);
    let ik_v = rng.vec(d.idx_head_dim * ne, 0.2);
    let qn_v = rng
        .vec(d.head_dim, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let kn_v = rng
        .vec(d.head_dim, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let iqn_v = rng
        .vec(d.idx_head_dim, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();
    let ikn_v = rng
        .vec(d.idx_head_dim, 0.5)
        .into_iter()
        .map(|x| 0.5 + x.abs())
        .collect::<Vec<_>>();

    let (qb, kb, vb, ob, iqb, ikb, qnb, knb, iqnb, iknb) = (
        f32_bytes(&q_v),
        f32_bytes(&k_v),
        f32_bytes(&v_v),
        f32_bytes(&o_v),
        f32_bytes(&iq_v),
        f32_bytes(&ik_v),
        f32_bytes(&qn_v),
        f32_bytes(&kn_v),
        f32_bytes(&iqn_v),
        f32_bytes(&ikn_v),
    );
    let views = QsaViews {
        q: QTensor::new("q", G::F32, [ne, 2 * d.q_dim(), 1], &qb).unwrap(),
        k: QTensor::new("k", G::F32, [ne, d.kv_dim(), 1], &kb).unwrap(),
        v: QTensor::new("v", G::F32, [ne, d.kv_dim(), 1], &vb).unwrap(),
        q_norm: QTensor::new("qn", G::F32, [d.head_dim, 1, 1], &qnb).unwrap(),
        k_norm: QTensor::new("kn", G::F32, [d.head_dim, 1, 1], &knb).unwrap(),
        o: QTensor::new("o", G::F32, [d.q_dim(), ne, 1], &ob).unwrap(),
        idx_q: QTensor::new("iq", G::F32, [ne, d.idx_n_head * d.idx_head_dim, 1], &iqb).unwrap(),
        idx_k: QTensor::new("ik", G::F32, [ne, d.idx_head_dim, 1], &ikb).unwrap(),
        idx_q_norm: QTensor::new("iqn", G::F32, [d.idx_head_dim, 1, 1], &iqnb).unwrap(),
        idx_k_norm: QTensor::new("ikn", G::F32, [d.idx_head_dim, 1, 1], &iknb).unwrap(),
    };
    let w = b.prepare_attention(&d, &views).unwrap();

    // Cross a kpool=8 boundary (70 -> 75),
    // truncate back to 71 (incomplete block [64..71]), then append 4 new tokens and compare
    // against a clean reference that never saw the discarded tokens [71..75].
    let pre = rng.vec(70 * ne, 0.3);
    let ver = rng.vec(5 * ne, 0.3); // positions 70..75 (crosses block boundary 72)
    let cont = rng.vec(4 * ne, 0.3); // positions 71..75 after truncate

    let run = |st: &mut _, xs: &[f32], n: usize| -> Vec<f32> {
        let mut xb = b.alloc(n * ne).unwrap();
        let mut yb = b.alloc(n * ne).unwrap();
        b.upload(xs, &mut xb).unwrap();
        b.sparse_attention(&d, &w, &xb, st, &mut yb, n).unwrap();
        let mut out = vec![0f32; n * ne];
        b.download(&yb, &mut out).unwrap();
        out
    };

    // Reference: pre (70) + ver[..1] (1 -> 71) + cont (4 -> 75).
    let mut st_ref = b.new_attention_state(&d).unwrap();
    run(&mut st_ref, &pre, 70);
    run(&mut st_ref, &ver[..ne], 1);
    let ref_cont = run(&mut st_ref, &cont, 4);
    let ref_mark = b.mark_attention(&d, &st_ref).unwrap();

    // Truncate path: pre (70) + ver (5 -> 75) -> truncate(71) + cont (4 -> 75).
    let mut st = b.new_attention_state(&d).unwrap();
    run(&mut st, &pre, 70);
    run(&mut st, &ver, 5);
    // Past the end: refused, nothing changed.
    assert!(!b.truncate_attention(&d, &mut st, 76).unwrap());
    assert_eq!(b.mark_attention(&d, &st).unwrap().len, 75);
    assert!(b.truncate_attention(&d, &mut st, 71).unwrap());
    assert_eq!(b.mark_attention(&d, &st).unwrap().len, 71);
    let got_cont = run(&mut st, &cont, 4);
    let got_mark = b.mark_attention(&d, &st).unwrap();

    assert_eq!(got_mark, ref_mark);
    for (i, (&g, &r)) in got_cont.iter().zip(&ref_cont).enumerate() {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "attention output mismatch at float {i}: got {g} vs ref {r}"
        );
    }
}

#[test]
fn argmax_on_the_device_matches_the_host() {
    let Some(b) = backend() else { return };
    let mut rng = Rng(0x00a2_63a8_0000_0001);
    for (rows, cols) in [(1, 1), (3, 255), (2, 256), (5, 1000), (4, 70_001)] {
        let mut v = rng.vec(rows * cols, 1.0);
        // equal maxima: the lower index wins, also across lanes and in the last column
        if cols >= 1000 {
            (v[7], v[300], v[cols - 1]) = (3.0, 3.0, 3.0);
            (v[cols + 513], v[2 * cols - 1]) = (2.0, 2.0);
            v[2 * cols..3 * cols].fill(-5.0);
        }
        let mut x = b.alloc(rows * cols).unwrap();
        b.upload(&v, &mut x).unwrap();
        let mut got = vec![Vec::new(); rows];
        b.top_k_rows(&x, rows, cols, 1, &mut got).unwrap();
        for (r, row) in v.chunks(cols).enumerate() {
            assert_eq!(
                got[r],
                rustico_backend::host::top_k(row, 1),
                "{rows}x{cols} row {r}"
            );
        }
        b.top_k_rows(&x, rows, cols, 3, &mut got).unwrap();
        assert_eq!(got[0], rustico_backend::host::top_k(&v[..cols], 3));
    }
}

//! Every op of `CudaBackend` against `CpuBackend` (the f32 reference) on small synthetic weights:
//! same views, same inputs, several batches so the per-sequence state (DeltaNet conv and
//! recurrence, KV cache and pooled keys, Engram window and conv history) is carried over.
//! Skipped without a GPU.
//!
//! Tolerance: max |gpu − cpu| / max |cpu| per output ≤ `TOL`. The GPU sums in a different order
//! (tree reductions, FMA), and the recurrent blocks accumulate the differences over the tokens.

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews, Rope, SharedExpertViews,
};
use rustico_backend::{Backend, QTensor};
use rustico_cpu::CpuBackend;
use rustico_cuda::{CudaBackend, CudaOptions, Device};
use rustico_gguf::GgmlType;

const TOL: f64 = 1e-5;

fn gpu() -> Option<CudaBackend> {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    // The f32 arithmetic of the reference (f32 matvec and SGEMM); the default fast paths
    // (q8_1 matvec, TF32 SGEMM) are checked against it where they are used.
    let mut o = CudaOptions::new(2 << 30);
    o.exact_matvec = true;
    Some(CudaBackend::with_options(0, o).unwrap())
}

/// Deterministic values in [-scale, scale] as f32 bytes.
fn bytes(len: usize, seed: u32, scale: f32) -> Vec<u8> {
    vals(len, seed, scale)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn vals(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32 / (1 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn view<'a>(name: &'a str, data: &'a [u8], shape: [usize; 3]) -> QTensor<'a> {
    QTensor::new(name, GgmlType::F32, shape, data).unwrap()
}

fn close(what: &str, got: &[f32], want: &[f32]) {
    close_tol(what, got, want, TOL)
}

fn close_tol(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0f64, f64::max)
        / scale.max(f64::MIN_POSITIVE);
    eprintln!("{what}: worst {worst:.1e} (scale {scale:.2})");
    assert!(worst <= tol, "{what}: {worst:.2e} > {tol:.0e}");
    assert!(got.iter().all(|v| v.is_finite()), "{what}: non-finite");
}

/// Uploads `x` to both backends.
fn both(g: &CudaBackend, x: &[f32]) -> (Vec<f32>, rustico_cuda::DeviceBuf) {
    let mut b = g.alloc(x.len()).unwrap();
    g.upload(x, &mut b).unwrap();
    (x.to_vec(), b)
}

fn down(g: &CudaBackend, b: &rustico_cuda::DeviceBuf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0; n];
    g.download(b, &mut v).unwrap();
    v
}

#[test]
fn simple_ops_match() {
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let (cols, rows, n) = (96, 40, 5);
    let wd = bytes(cols * rows, 1, 1.0);
    let wv = view("w", &wd, [cols, rows, 1]);
    let (wc, wg) = (
        c.prepare_matrix(&wv).unwrap(),
        g.prepare_matrix(&wv).unwrap(),
    );
    let (xc, xg) = both(&g, &vals(n * cols, 2, 1.0));

    let mut yc = c.alloc(n * rows).unwrap();
    let mut yg = g.alloc(n * rows).unwrap();
    c.matmul(&wc, &xc, &mut yc, n).unwrap();
    g.matmul(&wg, &xg, &mut yg, n).unwrap();
    close("matmul", &down(&g, &yg, n * rows), &yc);

    let toks = [3u32, 0, 39, 7];
    let mut ec = c.alloc(toks.len() * cols).unwrap();
    let mut eg = g.alloc(toks.len() * cols).unwrap();
    let (ewc, ewg) = (
        c.prepare_embedding(&wv).unwrap(),
        g.prepare_embedding(&wv).unwrap(),
    );
    c.embed(&ewc, &toks, &mut ec).unwrap();
    g.embed(&ewg, &toks, &mut eg).unwrap();
    assert_eq!(down(&g, &eg, toks.len() * cols), ec, "embed");
    assert!(g.embed(&ewg, &[40], &mut eg).is_err(), "out-of-range token");

    let nd = bytes(cols, 3, 1.0);
    let nv = view("norm", &nd, [cols, 1, 1]);
    let (nc, ng) = (
        c.prepare_vector(&nv).unwrap(),
        g.prepare_vector(&nv).unwrap(),
    );
    let mut rc = c.alloc(n * cols).unwrap();
    let mut rg = g.alloc(n * cols).unwrap();
    c.rms_norm(&nc, 1e-6, &xc, &mut rc, n).unwrap();
    g.rms_norm(&ng, 1e-6, &xg, &mut rg, n).unwrap();
    close("rms_norm", &down(&g, &rg, n * cols), &rc);

    let mut cg = g.alloc(10 * cols).unwrap();
    g.copy_rows(&xg, 1, &mut cg, 6, 3, cols).unwrap();
    let got = down(&g, &cg, 10 * cols);
    assert_eq!(&got[6 * cols..9 * cols], &xc[cols..4 * cols], "copy_rows");
    assert!(got[..6 * cols].iter().all(|&v| v == 0.0));
}

#[test]
fn hyper_connections_match() {
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let d = HcDims {
        n_embd: 64,
        count: 4,
        low_rank: 32,
        eps: 1e-6,
    };
    let (w, n) = (d.width(), 3);
    let norm = bytes(w, 1, 1.0);
    let down_inj = bytes(w * (d.low_rank + d.count), 2, 0.05);
    let down_plain = bytes(w * d.low_rank, 3, 0.05);
    let up = bytes(d.low_rank * w, 4, 0.2);
    let with = HcMixViews {
        norm: view("norm", &norm, [w, 1, 1]),
        down: view("down", &down_inj, [w, d.low_rank + d.count, 1]),
        up: view("up", &up, [d.low_rank, w, 1]),
    };
    let without = HcMixViews {
        down: view("down", &down_plain, [w, d.low_rank, 1]),
        ..with
    };
    let (xc, xg) = both(&g, &vals(n * d.n_embd, 5, 1.0));
    let mut rc = c.alloc(n * w).unwrap();
    let mut rg = g.alloc(n * w).unwrap();
    c.hc_init(&d, &xc, &mut rc, n).unwrap();
    g.hc_init(&d, &xg, &mut rg, n).unwrap();
    assert_eq!(down(&g, &rg, n * w), rc, "hc_init");
    // hc_concat: [e[t] | h[t][s]] rows, checked against the definition and across backends
    let (ec, eg) = both(&g, &vals(n * d.n_embd, 7, 1.0));
    let (hc_, hg) = both(&g, &vals(n * w, 8, 1.0));
    let mut oc = c.alloc(n * d.count * 2 * d.n_embd).unwrap();
    let mut og = g.alloc(n * d.count * 2 * d.n_embd).unwrap();
    c.hc_concat(&d, &ec, &hc_, &mut oc, n).unwrap();
    g.hc_concat(&d, &eg, &hg, &mut og, n).unwrap();
    for t in 0..n {
        for s in 0..d.count {
            let o = (t * d.count + s) * 2 * d.n_embd;
            assert_eq!(oc[o..o + d.n_embd], ec[t * d.n_embd..(t + 1) * d.n_embd]);
            let h = t * w + s * d.n_embd;
            assert_eq!(oc[o + d.n_embd..o + 2 * d.n_embd], hc_[h..h + d.n_embd]);
        }
    }
    assert_eq!(down(&g, &og, n * d.count * 2 * d.n_embd), oc, "hc_concat");
    // distinct streams
    let (rc, rg) = both(&g, &vals(n * w, 6, 2.0));

    for (name, v, inject) in [
        ("hc_mix inject", with, true),
        ("hc_mix final", without, false),
    ] {
        let (mc, mg) = (
            c.prepare_hc_mix(&d, &v).unwrap(),
            g.prepare_hc_mix(&d, &v).unwrap(),
        );
        let mut yc = c.alloc(n * d.n_embd).unwrap();
        let mut yg = g.alloc(n * d.n_embd).unwrap();
        let mut ic = c.alloc(n * d.count).unwrap();
        let mut ig = g.alloc(n * d.count).unwrap();
        if inject {
            c.hc_mix(&d, &mc, &rc, &mut yc, Some(&mut ic), n).unwrap();
            g.hc_mix(&d, &mg, &rg, &mut yg, Some(&mut ig), n).unwrap();
            close("hc_mix inject logits", &down(&g, &ig, n * d.count), &ic);
        } else {
            c.hc_mix(&d, &mc, &rc, &mut yc, None, n).unwrap();
            g.hc_mix(&d, &mg, &rg, &mut yg, None, n).unwrap();
            assert!(g.hc_mix(&d, &mg, &rg, &mut yg, Some(&mut ig), n).is_err());
        }
        close(name, &down(&g, &yg, n * d.n_embd), &yc);
    }

    let (oc, og) = both(&g, &vals(n * d.n_embd, 7, 1.0));
    let (ic, ig) = both(&g, &vals(n * d.count, 8, 3.0));
    let (mut rc, mut rg) = (rc, rg);
    c.hc_combine(&d, &mut rc, &oc, &ic, n).unwrap();
    g.hc_combine(&d, &mut rg, &og, &ig, n).unwrap();
    close("hc_combine", &down(&g, &rg, n * w), &rc);
}

#[test]
fn delta_net_matches() {
    delta_net_case(64, &[5, 1, 20, 1, 3]);
}

/// head_dim 128 with prefill batches: the chunked kernel (chunk boundaries inside and across
/// batches, a partial last chunk), then single tokens on the recurrent one, same state.
#[test]
fn delta_net_chunked_matches() {
    delta_net_case(128, &[40, 1, 70, 17, 3, 16]);
}

fn delta_net_case(head_dim: usize, batches: &[usize]) {
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let d = DeltaNetDims {
        n_k_heads: 2,
        n_v_heads: 4,
        head_dim,
        conv_kernel: 4,
        eps: 1e-6,
    };
    let ne = 64;
    let (ch, vd) = (d.conv_channels(), d.v_dim());
    let qkvz = bytes(ne * (ch + vd), 1, 0.15);
    let ba = bytes(ne * 2 * d.n_v_heads, 2, 0.3);
    let conv = bytes(d.conv_kernel * ch, 3, 0.5);
    let dt = bytes(d.n_v_heads, 4, 0.5);
    let a: Vec<u8> = vals(d.n_v_heads, 5, 1.0)
        .iter()
        .flat_map(|v| (-(v.abs() + 0.1)).to_le_bytes())
        .collect();
    let norm = bytes(d.head_dim, 6, 1.0);
    let out = bytes(vd * ne, 7, 0.1);
    let v = DeltaNetViews {
        qkvz: view("qkvz", &qkvz, [ne, ch + vd, 1]),
        beta_alpha: view("ba", &ba, [ne, 2 * d.n_v_heads, 1]),
        conv1d: view("conv", &conv, [d.conv_kernel, ch, 1]),
        dt_bias: view("dt", &dt, [d.n_v_heads, 1, 1]),
        a: view("a", &a, [d.n_v_heads, 1, 1]),
        norm: view("norm", &norm, [d.head_dim, 1, 1]),
        out: view("out", &out, [vd, ne, 1]),
    };
    let (wc, wg) = (
        c.prepare_delta_net(&d, &v).unwrap(),
        g.prepare_delta_net(&d, &v).unwrap(),
    );
    let (mut sc, mut sg) = (
        c.new_delta_net_state(&d).unwrap(),
        g.new_delta_net_state(&d).unwrap(),
    );
    for (i, &n) in batches.iter().enumerate() {
        let (xc, xg) = both(&g, &vals(n * ne, 10 + i as u32, 1.0));
        let mut yc = c.alloc(n * ne).unwrap();
        let mut yg = g.alloc(n * ne).unwrap();
        c.delta_net(&d, &wc, &xc, &mut sc, &mut yc, n).unwrap();
        g.delta_net(&d, &wg, &xg, &mut sg, &mut yg, n).unwrap();
        close(
            &format!("delta_net batch {i} ({n} tokens)"),
            &down(&g, &yg, n * ne),
            &yc,
        );
    }
}

#[test]
fn sparse_attention_matches() {
    let Some(g) = gpu() else { return };
    sparse_attention_case(&g, "f32", TOL, 16);
    // Every cell kept (dense up to 4388 positions): the decode attention splits them over up
    // to 18 blocks. (With a real selection the CPU and GPU indexer scores can differ by an ulp
    // at the top-k boundary and pick different blocks: `block_selection_matches_host` checks the
    // selection on the same scores.)
    sparse_attention_case(&g, "f32 dense", TOL, 1 << 15);
    // Quantized caches against the f32 reference: f16 rounding (2^-11 relative), q8_0 blocks
    // (amax / 254 per block of 32), averaged by the softmax.
    // q4_0: step amax / 8 per block of 32 (error ≤ amax / 16 per value).
    for (ty, name, tol) in [
        (GgmlType::F16, "f16", 2e-3),
        (GgmlType::Q8_0, "q8_0", 2e-2),
        (GgmlType::Q4_0, "q4_0", 2e-1),
    ] {
        let mut o = CudaOptions::new(1 << 30);
        (o.cache_k, o.cache_v, o.max_ctx) = (ty, ty, 400);
        o.exact_matvec = true;
        let g = CudaBackend::with_options(0, o).unwrap();
        sparse_attention_case(&g, name, tol, 16);
    }
    // Rows in mapped RAM: decode reads them over PCIe, batches ≥ 16 tokens through a VRAM copy;
    // allocated for the context, or grown on demand (host copy of the rows).
    for (max_ctx, top_k, name) in [
        (400, 16, "q8_0 ram"),
        (0, 16, "q8_0 ram grown"),
        (0, 1 << 15, "q8_0 ram dense"),
    ] {
        let mut o = CudaOptions::new(1 << 30);
        (o.cache_k, o.cache_v, o.max_ctx) = (GgmlType::Q8_0, GgmlType::Q8_0, max_ctx);
        o.exact_matvec = true;
        o.kv_host = true;
        let g = CudaBackend::with_options(0, o).unwrap();
        sparse_attention_case(&g, name, 2e-2, top_k);
    }
    let mut o = CudaOptions::new(1 << 30);
    o.exact_matvec = true;
    o.kv_host = true;
    let g = CudaBackend::with_options(0, o).unwrap();
    sparse_attention_case(&g, "f32 ram", TOL, 16);
}

fn sparse_attention_case(g: &CudaBackend, kv: &str, tol: f64, top_k: usize) {
    sparse_attention_dims(g, kv, tol, top_k, 4, 64);
}

/// The prefill attention on tensor cores (`qsa_flash_*`): the model's shape (16 query heads over
/// 2 KV heads of 256), f16 products, dense then sparse, against the f32 reference.
#[test]
fn flash_attention_matches() {
    if Device::count() == 0 {
        return;
    }
    for (kv, k) in [
        ("f32", GgmlType::F32),
        ("q8_0", GgmlType::Q8_0),
        ("q4_0", GgmlType::Q4_0),
    ] {
        let mut o = CudaOptions::new(2 << 30);
        o.exact_matvec = true;
        o.flash_attention = Some(true);
        (o.cache_k, o.cache_v) = (k, k);
        let g = CudaBackend::with_options(0, o).unwrap();
        // f16 Q, K, P and V: ~1e-3 relative.
        let tol = match kv {
            "f32" => 4e-3,
            "q8_0" => 2e-2,
            _ => 2e-1,
        };
        sparse_attention_dims(&g, &format!("flash {kv}"), tol, 16, 16, 256);
        sparse_attention_dims(&g, &format!("flash {kv} dense"), tol, 1 << 15, 16, 256);
    }
}

/// Paged K/V rows (pages mapped on demand, a larger range with the rows copied past the
/// reserved one) give the same results as rows grown by copy; the statistics follow the
/// states.
#[test]
fn paged_kv_matches_copy() {
    if Device::count() == 0 {
        return;
    }
    let mk = |paged: bool| {
        let mut o = CudaOptions::new(1 << 30);
        (o.cache_k, o.cache_v, o.max_ctx) = (GgmlType::F32, GgmlType::F32, 300);
        o.exact_matvec = true;
        o.paged_kv = paged;
        CudaBackend::with_options(0, o).unwrap()
    };
    let (gp, gc) = (mk(true), mk(false));
    let Some(s0) = gp.kv_paged_stats() else {
        eprintln!("no virtual memory management: skipped");
        return;
    };
    assert_eq!(s0.mapped, 0);
    assert!(gc.kv_paged_stats().is_none());
    let d = QsaDims {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 64,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32,
            freq_base: 10000.0,
            sections: [6, 5, 5, 0],
            interleaved: true,
        },
        idx_n_head: 2,
        idx_head_dim: 32,
        kpool: 4,
        top_k: 16,
    };
    let ne = 64;
    let (qd, kvd, ihd) = (d.q_dim(), d.kv_dim(), d.idx_head_dim);
    let q = bytes(ne * 2 * qd, 1, 0.2);
    let k = bytes(ne * kvd, 2, 0.2);
    let vv = bytes(ne * kvd, 3, 0.2);
    let qn = bytes(d.head_dim, 4, 1.0);
    let kn = bytes(d.head_dim, 5, 1.0);
    let o = bytes(qd * ne, 6, 0.1);
    let iq = bytes(ne * d.idx_n_head * ihd, 7, 0.2);
    let ik = bytes(ne * ihd, 8, 0.2);
    let iqn = bytes(ihd, 9, 1.0);
    let ikn = bytes(ihd, 10, 1.0);
    let v = QsaViews {
        q: view("q", &q, [ne, 2 * qd, 1]),
        k: view("k", &k, [ne, kvd, 1]),
        v: view("v", &vv, [ne, kvd, 1]),
        q_norm: view("qn", &qn, [d.head_dim, 1, 1]),
        k_norm: view("kn", &kn, [d.head_dim, 1, 1]),
        o: view("o", &o, [qd, ne, 1]),
        idx_q: view("iq", &iq, [ne, d.idx_n_head * ihd, 1]),
        idx_k: view("ik", &ik, [ne, ihd, 1]),
        idx_q_norm: view("iqn", &iqn, [ihd, 1, 1]),
        idx_k_norm: view("ikn", &ikn, [ihd, 1, 1]),
    };
    let (wp, wc) = (
        gp.prepare_attention(&d, &v).unwrap(),
        gc.prepare_attention(&d, &v).unwrap(),
    );
    let (mut sp, mut sc) = (
        gp.new_attention_state(&d).unwrap(),
        gc.new_attention_state(&d).unwrap(),
    );
    // f32 rows of 512 bytes, 4096 per 2 MiB page: past the 300 reserved rows (one page), then
    // over page boundaries.
    let kvb = kvd * 4;
    for (i, n) in [5usize, 1, 290, 1, 512, 3, 3000, 2000, 3000, 1]
        .into_iter()
        .enumerate()
    {
        let x = vals(n * ne, 70 + i as u32, 1.0);
        let (xp, xc) = (both(&gp, &x).1, both(&gc, &x).1);
        let mut yp = gp.alloc(n * ne).unwrap();
        let mut yc = gc.alloc(n * ne).unwrap();
        gp.sparse_attention(&d, &wp, &xp, &mut sp, &mut yp, n)
            .unwrap();
        gc.sparse_attention(&d, &wc, &xc, &mut sc, &mut yc, n)
            .unwrap();
        assert_eq!(
            down(&gp, &yp, n * ne),
            down(&gc, &yc, n * ne),
            "batch {i} ({n} tokens)"
        );
        let st = gp.kv_paged_stats().unwrap();
        assert_eq!(st.used, 2 * sp.len() * kvb, "batch {i}");
        assert!(st.mapped >= st.used && st.reserved >= st.mapped, "{st:?}");
        // On demand: at most one page per cache beyond the rows written.
        assert!(st.mapped <= st.used + 2 * (2 << 20), "{st:?}");
    }
    let st = gp.kv_paged_stats().unwrap();
    eprintln!("paged KV: {st:?}");
    // The pages are charged to the pool budget and returned with the state (with its other
    // buffers).
    let in_use = gp.pool_stats().in_use;
    drop(sp);
    assert!(gp.pool_stats().in_use <= in_use - st.mapped);
    let st = gp.kv_paged_stats().unwrap();
    assert_eq!((st.mapped, st.used, st.reserved), (0, 0, 0));
}

fn sparse_attention_dims(
    g: &CudaBackend,
    kv: &str,
    tol: f64,
    top_k: usize,
    n_head: usize,
    head_dim: usize,
) {
    let c = CpuBackend::new();
    let d = QsaDims {
        n_head,
        n_head_kv: 2,
        head_dim,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32.min(head_dim),
            freq_base: 10000.0,
            sections: [6, 5, 5, 0],
            interleaved: true,
        },
        idx_n_head: 2,
        idx_head_dim: 32,
        kpool: 4,
        top_k,
    };
    let ne = 64;
    let (qd, kvd, ihd) = (d.q_dim(), d.kv_dim(), d.idx_head_dim);
    let q = bytes(ne * 2 * qd, 1, 0.2);
    let k = bytes(ne * kvd, 2, 0.2);
    let vv = bytes(ne * kvd, 3, 0.2);
    let qn = bytes(d.head_dim, 4, 1.0);
    let kn = bytes(d.head_dim, 5, 1.0);
    let o = bytes(qd * ne, 6, 0.1);
    let iq = bytes(ne * d.idx_n_head * ihd, 7, 0.2);
    let ik = bytes(ne * ihd, 8, 0.2);
    let iqn = bytes(ihd, 9, 1.0);
    let ikn = bytes(ihd, 10, 1.0);
    let v = QsaViews {
        q: view("q", &q, [ne, 2 * qd, 1]),
        k: view("k", &k, [ne, kvd, 1]),
        v: view("v", &vv, [ne, kvd, 1]),
        q_norm: view("qn", &qn, [d.head_dim, 1, 1]),
        k_norm: view("kn", &kn, [d.head_dim, 1, 1]),
        o: view("o", &o, [qd, ne, 1]),
        idx_q: view("iq", &iq, [ne, d.idx_n_head * ihd, 1]),
        idx_k: view("ik", &ik, [ne, ihd, 1]),
        idx_q_norm: view("iqn", &iqn, [ihd, 1, 1]),
        idx_k_norm: view("ikn", &ikn, [ihd, 1, 1]),
    };
    let (wc, wg) = (
        c.prepare_attention(&d, &v).unwrap(),
        g.prepare_attention(&d, &v).unwrap(),
    );
    let (mut sc, mut sg) = (
        c.new_attention_state(&d).unwrap(),
        g.new_attention_state(&d).unwrap(),
    );
    // Dense up to 19 positions (4 blocks kept + tail), sparse after; the cache grows past 256.
    // Then past 1024 visible blocks (the GPU selection compacts in chunks of 1024 blocks).
    let mut batches = vec![3usize, 7, 1, 1, 9, 1, 30, 1, 230, 1, 5];
    batches.extend([512; 8]);
    batches.extend([1, 2]);
    for (i, n) in batches.into_iter().enumerate() {
        let (xc, xg) = both(g, &vals(n * ne, 40 + i as u32, 1.0));
        let mut yc = c.alloc(n * ne).unwrap();
        let mut yg = g.alloc(n * ne).unwrap();
        c.sparse_attention(&d, &wc, &xc, &mut sc, &mut yc, n)
            .unwrap();
        g.sparse_attention(&d, &wg, &xg, &mut sg, &mut yg, n)
            .unwrap();
        close_tol(
            &format!(
                "sparse_attention {kv} batch {i} ({n} tokens, {} cached)",
                sg.len()
            ),
            &down(g, &yg, n * ne),
            &yc,
            tol,
        );
    }
}

#[test]
fn moe_matches() {
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let d = MoeDims {
        n_expert: 8,
        n_used: 3,
    };
    let (ne, ff, sff) = (64, 32, 64);
    let router = bytes(ne * d.n_expert, 1, 0.5);
    let up = bytes(ne * ff * d.n_expert, 2, 0.2);
    let gate = bytes(ne * ff * d.n_expert, 3, 0.2);
    let dn = bytes(ff * ne * d.n_expert, 4, 0.2);
    let (su, sg, sd, si) = (
        bytes(ne * sff, 5, 0.2),
        bytes(ne * sff, 6, 0.2),
        bytes(sff * ne, 7, 0.2),
        bytes(ne, 8, 0.3),
    );
    let shared = SharedExpertViews {
        up: view("su", &su, [ne, sff, 1]),
        gate: view("sg", &sg, [ne, sff, 1]),
        down: view("sd", &sd, [sff, ne, 1]),
        gate_inp: view("si", &si, [ne, 1, 1]),
    };
    let base = MoeViews {
        router: view("router", &router, [ne, d.n_expert, 1]),
        up: view("up", &up, [ne, ff, d.n_expert]),
        gate: view("gate", &gate, [ne, ff, d.n_expert]),
        down: view("down", &dn, [ff, ne, d.n_expert]),
        shared: Some(shared),
    };
    for (name, v) in [
        ("moe+shared", base),
        (
            "moe",
            MoeViews {
                shared: None,
                ..base
            },
        ),
    ] {
        let (wc, wg) = (
            c.prepare_moe(&d, &v).unwrap(),
            g.prepare_moe(&d, &v).unwrap(),
        );
        for n in [1usize, 6, 40] {
            let (xc, xg) = both(&g, &vals(n * ne, n as u32, 1.0));
            let mut yc = c.alloc(n * ne).unwrap();
            let mut yg = g.alloc(n * ne).unwrap();
            c.moe_ffn(&d, &wc, &xc, &mut yc, n).unwrap();
            g.moe_ffn(&d, &wg, &xg, &mut yg, n).unwrap();
            close(&format!("{name} × {n}"), &down(&g, &yg, n * ne), &yc);
        }
    }
}

#[test]
fn engram_matches() {
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let p = EngramParams {
        n_embd: 64,
        count: 4,
        eps: 1e-6,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 32,
        conv_kernel: 4,
        eos: 2,
        multipliers: vec![1_000_003, 998_244_353, 1_000_000_007],
        offsets: vec![0, 250, 500, 750],
        vocab_sizes: vec![250, 241, 239, 233],
    };
    let (ne, w, nh, hd) = (p.n_embd, p.width(), p.n_heads(), p.head_dim);
    let table = bytes(1000 * hd, 1, 1.0);
    let key = bytes(nh * hd * w, 2, 0.1);
    let value = bytes(nh * hd * ne, 3, 0.1);
    let (nk, nq, ncv) = (bytes(w, 4, 1.0), bytes(w, 5, 1.0), bytes(w, 6, 1.0));
    let conv = bytes(p.conv_kernel * w, 7, 0.5);
    let v = EngramViews {
        table: view("table", &table, [hd, 1000, 1]),
        key: view("key", &key, [nh * hd, w, 1]),
        value: view("value", &value, [nh * hd, ne, 1]),
        norm_key: view("nk", &nk, [w, 1, 1]),
        norm_query: view("nq", &nq, [w, 1, 1]),
        norm_conv: view("nc", &ncv, [w, 1, 1]),
        conv1d: view("conv", &conv, [p.conv_kernel, w, 1]),
    };
    let (wc, wg) = (
        c.prepare_engram(&p, &v).unwrap(),
        g.prepare_engram(&p, &v).unwrap(),
    );
    let (mut sc, mut sg) = (
        c.new_engram_state(&p).unwrap(),
        g.new_engram_state(&p).unwrap(),
    );
    let tokens: [&[u32]; 4] = [&[5, 9, 2, 17], &[4], &[2, 2, 8, 30, 31, 6, 7], &[11]];
    for (i, toks) in tokens.into_iter().enumerate() {
        let n = toks.len();
        let (mut rc, mut rg) = both(&g, &vals(n * w, 60 + i as u32, 1.0));
        c.engram(&p, &wc, toks, &mut sc, &mut rc).unwrap();
        g.engram(&p, &wg, toks, &mut sg, &mut rg).unwrap();
        close(&format!("engram batch {i}"), &down(&g, &rg, n * w), &rc);
    }
}

/// Random IQ3_S blocks with sane f16 scales (every grid index and sign pattern is valid).
fn iq3s_bytes(blocks: usize, seed: u32) -> Vec<u8> {
    let mut b: Vec<u8> = vals(blocks * 110 / 4 + 1, seed, 1.0)
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .take(blocks * 110)
        .collect();
    for (i, blk) in b.chunks_exact_mut(110).enumerate() {
        // f16 in [2^-8, 2^-7)
        let h: u16 = (7 << 10) | ((i as u16).wrapping_mul(37) & 0x3ff);
        blk[0..2].copy_from_slice(&h.to_le_bytes());
    }
    b
}

/// The hybrid MoE: experts on the CPU (Q8_K activations, compared with the reference emulating
/// ggml's rounding), experts in the VRAM cache once uploaded (compared with the all-VRAM
/// backend), experts uploaded for a prefill batch.
#[test]
fn hybrid_moe_matches() {
    use rustico_cuda::{CudaOptions, ExpertPlacement};
    if Device::count() == 0 {
        return;
    }
    let c = CpuBackend::new();
    let d = MoeDims {
        n_expert: 8,
        n_used: 3,
    };
    let (ne, ff) = (256, 256);
    let router = bytes(ne * d.n_expert, 1, 0.5);
    let blocks = ne * ff * d.n_expert / 256;
    let (up, gate, dn) = (
        iq3s_bytes(blocks, 2),
        iq3s_bytes(blocks, 3),
        iq3s_bytes(blocks, 4),
    );
    let q = |name: &'static str, data: &'static [u8], shape| {
        QTensor::new(name, GgmlType::IQ3_S, shape, data).unwrap()
    };
    let (up, gate, dn): (&'static [u8], &'static [u8], &'static [u8]) = (
        Box::leak(up.into_boxed_slice()),
        Box::leak(gate.into_boxed_slice()),
        Box::leak(dn.into_boxed_slice()),
    );
    let v = MoeViews {
        router: view("router", &router, [ne, d.n_expert, 1]),
        up: q("blk.0.ffn_up_exps.weight", up, [ne, ff, d.n_expert]),
        gate: q("blk.0.ffn_gate_exps.weight", gate, [ne, ff, d.n_expert]),
        down: q("blk.0.ffn_down_exps.weight", dn, [ff, ne, d.n_expert]),
        shared: None,
    };
    let hybrid_with = |slots: usize, prefetch: usize| {
        let mut o = CudaOptions::new(1 << 30);
        o.prefetch_experts = prefetch;
        o.experts = ExpertPlacement::Hybrid {
            slots_per_layer: slots,
        };
        o.cpu_threads = 3;
        o.max_uploads_per_layer = 8;
        o.exact_matvec = true; // f32 products, comparable with the reference
        o.prefill_group = 3; // several streamed groups per layer in the prefill case
        CudaBackend::with_options(0, o).unwrap()
    };
    let hybrid = |slots: usize| hybrid_with(slots, 0);
    let wc = c.prepare_moe(&d, &v).unwrap();
    let run_cpu = |x: &[f32], n: usize, round: bool| {
        rustico_cpu::reference::ggml_round::set_enabled(round);
        let mut y = c.alloc(n * ne).unwrap();
        c.moe_ffn(&d, &wc, &x.to_vec(), &mut y, n).unwrap();
        rustico_cpu::reference::ggml_round::set_enabled(false);
        y
    };
    let run_gpu = |g: &CudaBackend, w, x: &[f32], n: usize| {
        let (_, xg) = both(g, x);
        let mut y = g.alloc(n * ne).unwrap();
        g.moe_ffn(&d, w, &xg, &mut y, n).unwrap();
        down(g, &y, n * ne)
    };

    // No slots: every expert on the CPU.
    let g0 = hybrid(0);
    let w0 = g0.prepare_moe(&d, &v).unwrap();
    // A row's output does not depend on the other rows of its batch (the f32 path; the q8_1
    // path of production below): 8 rows at once against 4 + 4.
    for exact in [true, false] {
        let mut o = CudaOptions::new(1 << 30);
        o.experts = ExpertPlacement::Hybrid { slots_per_layer: 0 };
        o.cpu_threads = 3;
        o.exact_matvec = exact;
        let g = CudaBackend::with_options(0, o).unwrap();
        let w = g.prepare_moe(&d, &v).unwrap();
        let x = vals(8 * ne, 77, 1.0);
        let run = |x: &[f32], n: usize| {
            let (_, xg) = both(&g, x);
            let mut y = g.alloc(n * ne).unwrap();
            g.moe_ffn(&d, &w, &xg, &mut y, n).unwrap();
            down(&g, &y, n * ne)
        };
        let all = run(&x, 8);
        let mut halves = run(&x[..4 * ne], 4);
        halves.extend(run(&x[4 * ne..], 4));
        let diff = all
            .iter()
            .zip(&halves)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            diff, 0.0,
            "hybrid CPU experts, exact {exact}: 8 rows vs 4 + 4"
        );
    }
    for n in [1usize, 6] {
        let x = vals(n * ne, 10 + n as u32, 1.0);
        close(
            &format!("hybrid CPU × {n}"),
            &run_gpu(&g0, &w0, &x, n),
            &run_cpu(&x, n, true),
        );
    }
    // Prefill batch: experts uploaded and run on the GPU in f32.
    let x = vals(40 * ne, 50, 1.0);
    close(
        "hybrid prefill × 40",
        &run_gpu(&g0, &w0, &x, 40),
        &run_cpu(&x, 40, false),
    );

    // Every expert cached once uploaded: then the result is the all-VRAM one.
    let g1 = hybrid(8);
    let w1 = g1.prepare_moe(&d, &v).unwrap();
    let mut ov = CudaOptions::new(1 << 30);
    ov.exact_matvec = true;
    let gv = CudaBackend::with_options(0, ov).unwrap();
    let wv = gv.prepare_moe(&d, &v).unwrap();
    for i in 0..20 {
        run_gpu(&g1, &w1, &vals(6 * ne, 100 + i, 1.0), 6);
        g1.synchronize().unwrap();
    }
    let st = g1.expert_stats().unwrap();
    assert_eq!(st.uploads, 8, "{st:?}");
    std::thread::sleep(std::time::Duration::from_millis(50));
    let x = vals(6 * ne, 7, 1.0);
    let (a, b) = (run_gpu(&g1, &w1, &x, 6), run_gpu(&gv, &wv, &x, 6));
    close("hybrid all cached × 6", &a, &b);
    let st2 = g1.expert_stats().unwrap();
    assert_eq!(st2.misses, st.misses, "no miss once every expert is cached");

    // Experimental prefetch (the "next" layer is this one): experts start uploading before
    // the MoE; only the placement changes, not the result.
    let gp = hybrid_with(4, 3);
    let wp = gp.prepare_moe(&d, &v).unwrap();
    for i in 0..6u32 {
        let x = vals(2 * ne, 200 + i, 1.0);
        let (_, xg) = both(&gp, &x);
        gp.moe_prefetch(&d, &wp, &xg, 2).unwrap();
        // GPU experts in f32, CPU ones on Q8_K activations: against the f32 reference with the
        // activation rounding's tolerance (a wrong expert would be off by O(1)).
        close_tol(
            &format!("hybrid prefetch × 2 (step {i})"),
            &run_gpu(&gp, &wp, &x, 2),
            &run_cpu(&x, 2, false),
            3e-2,
        );
    }
    assert!(gp.moe_profile().prefetched > 0);

    // The default decode path: every expert of the layer in one grouped integer-dot launch per
    // product (q8_1 activations before gate/up and before down), against the f32 one.
    let gq = CudaBackend::new(0, 1 << 30).unwrap();
    let wq = gq.prepare_moe(&d, &v).unwrap();
    for n in [1usize, 6] {
        let x = vals(n * ne, 70 + n as u32, 1.0);
        let (a, b) = (run_gpu(&gq, &wq, &x, n), run_gpu(&gv, &wv, &x, n));
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (*p as f64 - *q as f64).abs())
            .fold(0f64, f64::max)
            / scale;
        eprintln!("grouped q8_1 × {n}: worst {worst:.1e} against f32");
        assert!(worst < 2e-2, "grouped q8_1 × {n}: {worst:.1e}");
    }
}

#[test]
fn block_selection_matches_host() {
    let Some(g) = gpu() else { return };
    let mut d = QsaDims {
        n_head: 1,
        n_head_kv: 1,
        head_dim: 32,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32,
            freq_base: 10000.0,
            sections: [6, 5, 5, 0],
            interleaved: true,
        },
        idx_n_head: 1,
        idx_head_dim: 32,
        kpool: 4,
        top_k: 1024,
    };
    // Up to 3000 visible blocks (several compaction chunks); scores with many exact ties
    // (zeros, as the ReLU of the indexer gives, and repeated values).
    for (top_k, nblk, n) in [(1024usize, 3000usize, 5usize), (16, 70, 3), (2048, 600, 2)] {
        d.top_k = top_k;
        let pos0 = nblk * 4 - n - 2;
        let mut sc = vals(n * nblk, top_k as u32, 1.0);
        for (i, v) in sc.iter_mut().enumerate() {
            if i % 3 == 0 {
                *v = 0.0;
            } else if i % 7 == 0 {
                *v = 0.25;
            }
        }
        let got = g.select_blocks(&d, &sc, n, pos0).unwrap();
        for t in 0..n {
            let p = pos0 + t;
            let visible = (p + 1) / d.kpool;
            let mut want: Vec<i32> =
                rustico_backend::host::select_positions(&d, p, &sc[t * nblk..t * nblk + visible])
                    .into_iter()
                    .map(|c| c as i32)
                    .collect();
            let mut g2 = got[t].clone();
            want.sort_unstable();
            g2.sort_unstable();
            assert_eq!(g2, want, "top {top_k}, {nblk} blocks, token {t}");
        }
    }
}

/// Decode time of the sparse attention op with the model's dimensions (16 heads, 2 KV heads,
/// hd 256, indexer 4 × 128, top-k 2048, q8_0 cache) at a 16k-token context: short, to stay
/// below the laptop GPU's thermal throttling.
/// `cargo test --release -p rustico-cuda --test backend_ops bench_sparse -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_sparse_attention_decode() {
    if Device::count() == 0 {
        return;
    }
    for (kv_host, slots) in [(false, 0), (true, 0), (true, 2048), (true, 4096)] {
        bench_sparse_attention_with(kv_host, slots);
    }
}

fn bench_sparse_attention_with(kv_host: bool, slots: usize) {
    let mut o = CudaOptions::new(3 << 30);
    (o.cache_k, o.cache_v, o.max_ctx) = (GgmlType::Q8_0, GgmlType::Q8_0, 16384 + 512);
    o.kv_host = kv_host;
    o.kv_cache_blocks = slots;
    let g = CudaBackend::with_options(0, o).unwrap();
    let d = QsaDims {
        n_head: 16,
        n_head_kv: 2,
        head_dim: 256,
        eps: 1e-6,
        rope: Rope {
            n_dims: 64,
            freq_base: 10000000.0,
            sections: [11, 11, 10, 0],
            interleaved: true,
        },
        idx_n_head: 4,
        idx_head_dim: 128,
        kpool: 4,
        top_k: 2048,
    };
    let ne = 2048;
    let (qd, kvd, ihd) = (d.q_dim(), d.kv_dim(), d.idx_head_dim);
    let q = bytes(ne * 2 * qd, 1, 0.02);
    let k = bytes(ne * kvd, 2, 0.02);
    let vv = bytes(ne * kvd, 3, 0.02);
    let qn = bytes(d.head_dim, 4, 1.0);
    let kn = bytes(d.head_dim, 5, 1.0);
    let ow = bytes(qd * ne, 6, 0.02);
    let iq = bytes(ne * d.idx_n_head * ihd, 7, 0.02);
    let ik = bytes(ne * ihd, 8, 0.02);
    let iqn = bytes(ihd, 9, 1.0);
    let ikn = bytes(ihd, 10, 1.0);
    let v = QsaViews {
        q: view("q", &q, [ne, 2 * qd, 1]),
        k: view("k", &k, [ne, kvd, 1]),
        v: view("v", &vv, [ne, kvd, 1]),
        q_norm: view("qn", &qn, [d.head_dim, 1, 1]),
        k_norm: view("kn", &kn, [d.head_dim, 1, 1]),
        o: view("o", &ow, [qd, ne, 1]),
        idx_q: view("iq", &iq, [ne, d.idx_n_head * ihd, 1]),
        idx_k: view("ik", &ik, [ne, ihd, 1]),
        idx_q_norm: view("iqn", &iqn, [ihd, 1, 1]),
        idx_k_norm: view("ikn", &ikn, [ihd, 1, 1]),
    };
    let w = g.prepare_attention(&d, &v).unwrap();
    let mut st = g.new_attention_state(&d).unwrap();
    let (_, x) = both(&g, &vals(512 * ne, 11, 1.0));
    let mut y = g.alloc(512 * ne).unwrap();
    let t_fill = std::time::Instant::now();
    for _ in 0..32 {
        g.sparse_attention(&d, &w, &x, &mut st, &mut y, 512)
            .unwrap();
    }
    g.download(&y, &mut vec![0f32; 512 * ne]).unwrap();
    let t_fill = t_fill.elapsed();
    // Decode inputs in turn: the kept blocks change from step to step.
    let x1: Vec<_> = (0..16)
        .map(|i| both(&g, &vals(ne, 12 + i, 1.0)).1)
        .collect();
    let mut y1 = g.alloc(ne).unwrap();
    let mut out = vec![0f32; ne];
    g.download(&y, &mut vec![0f32; 512 * ne]).unwrap();
    let reps = 200;
    let t = std::time::Instant::now();
    for r in 0..reps {
        g.sparse_attention(&d, &w, &x1[r % 16], &mut st, &mut y1, 1)
            .unwrap();
    }
    g.download(&y1, &mut out).unwrap();
    let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let fill = t_fill.as_secs_f64() * 1e3 / 32.0;
    let hit = g.kv_block_stats().unwrap().map_or(String::new(), |(h, c)| {
        format!(
            ", block cache {slots} slots: {:.1}% served",
            100.0 * h as f64 / (h + c) as f64
        )
    });
    eprintln!(
        "sparse attention (KV in {}) at {} cached: decode {us:.0} µs/call, 512-token batch \
         {fill:.1} ms{hit}",
        if kv_host { "RAM" } else { "VRAM" },
        st.len()
    );
}

/// The decode block cache (rows in RAM) gives the same outputs, bit for bit, as the rows in
/// VRAM: same kernels and rows, only the cells' addresses differ. 1100 slots for ~1300 blocks:
/// blocks are evicted, steps of 3 tokens (up to 1545 blocks) fall back to reading RAM, and the
/// incomplete block is copied again as decode and a 20-token batch fill it.
#[test]
fn kv_block_cache_matches_vram() {
    if Device::count() == 0 {
        return;
    }
    let d = QsaDims {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 64,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32,
            freq_base: 10000.0,
            sections: [6, 5, 5, 0],
            interleaved: true,
        },
        idx_n_head: 2,
        idx_head_dim: 64,
        kpool: 4,
        top_k: 2048,
    };
    let ne = 128;
    let (qd, kvd, ihd) = (d.q_dim(), d.kv_dim(), d.idx_head_dim);
    let q = bytes(ne * 2 * qd, 1, 0.05);
    let k = bytes(ne * kvd, 2, 0.05);
    let vv = bytes(ne * kvd, 3, 0.05);
    let qn = bytes(d.head_dim, 4, 1.0);
    let kn = bytes(d.head_dim, 5, 1.0);
    let ow = bytes(qd * ne, 6, 0.05);
    let iq = bytes(ne * d.idx_n_head * ihd, 7, 0.1);
    let ik = bytes(ne * ihd, 8, 0.1);
    let iqn = bytes(ihd, 9, 1.0);
    let ikn = bytes(ihd, 10, 1.0);
    let v = QsaViews {
        q: view("q", &q, [ne, 2 * qd, 1]),
        k: view("k", &k, [ne, kvd, 1]),
        v: view("v", &vv, [ne, kvd, 1]),
        q_norm: view("qn", &qn, [d.head_dim, 1, 1]),
        k_norm: view("kn", &kn, [d.head_dim, 1, 1]),
        o: view("o", &ow, [qd, ne, 1]),
        idx_q: view("iq", &iq, [ne, d.idx_n_head * ihd, 1]),
        idx_k: view("ik", &ik, [ne, ihd, 1]),
        idx_q_norm: view("iqn", &iqn, [ihd, 1, 1]),
        idx_k_norm: view("ikn", &ikn, [ihd, 1, 1]),
    };
    let make = |host: bool| {
        let mut o = CudaOptions::new(1 << 30);
        (o.cache_k, o.cache_v, o.max_ctx) = (GgmlType::Q8_0, GgmlType::Q8_0, 6000);
        o.kv_host = host;
        o.kv_cache_blocks = if host { 1100 } else { 0 };
        CudaBackend::with_options(0, o).unwrap()
    };
    let (gv, gr) = (make(false), make(true));
    let (wv, wr) = (
        gv.prepare_attention(&d, &v).unwrap(),
        gr.prepare_attention(&d, &v).unwrap(),
    );
    let (mut sv, mut sr) = (
        gv.new_attention_state(&d).unwrap(),
        gr.new_attention_state(&d).unwrap(),
    );
    let mut steps = vec![512usize; 10];
    steps.extend([1, 1, 2, 1, 3, 1, 1, 20, 1, 2, 1, 1, 1, 3, 2, 1]);
    steps.extend(std::iter::repeat_n(1, 30));
    for (i, n) in steps.into_iter().enumerate() {
        let x = vals(n * ne, 100 + i as u32, 1.0);
        let (xv, xr) = (both(&gv, &x).1, both(&gr, &x).1);
        let mut yv = gv.alloc(n * ne).unwrap();
        let mut yr = gr.alloc(n * ne).unwrap();
        gv.sparse_attention(&d, &wv, &xv, &mut sv, &mut yv, n)
            .unwrap();
        gr.sparse_attention(&d, &wr, &xr, &mut sr, &mut yr, n)
            .unwrap();
        let (mut ov, mut or) = (vec![0f32; n * ne], vec![0f32; n * ne]);
        gv.download(&yv, &mut ov).unwrap();
        gr.download(&yr, &mut or).unwrap();
        assert!(
            ov == or,
            "step {i} ({n} tokens at {}): block cache output differs",
            sr.len()
        );
    }
    let (hits, copies) = gr.kv_block_stats().unwrap().expect("cache used");
    eprintln!("block cache: {hits} blocks served, {copies} copied");
    assert!(hits > 0 && copies > 0);
}

/// Runs `batches` of inputs (seeded by their index in `seeds`) through sparse attention and
/// returns each batch's output.
fn attend<B: Backend>(
    b: &B,
    d: &QsaDims,
    w: &B::Attention<'_>,
    st: &mut B::AttentionState,
    batches: &[(usize, u32)],
    ne: usize,
) -> Vec<Vec<f32>> {
    let mut outs = Vec::new();
    for &(n, seed) in batches {
        let mut x = b.alloc(n * ne).unwrap();
        b.upload(&vals(n * ne, seed, 1.0), &mut x).unwrap();
        let mut y = b.alloc(n * ne).unwrap();
        b.sparse_attention(d, w, &x, st, &mut y, n).unwrap();
        let mut h = vec![0.0f32; n * ne];
        b.download(&y, &mut h).unwrap();
        outs.push(h);
    }
    outs
}

/// Checkpoint, more tokens, rewind, other tokens = the other tokens on a fresh sequence, bit for
/// bit, for sparse attention (selection active, mark inside a block), DeltaNet and Engram.
fn rewind_case<B: Backend>(b: &B, what: &str) {
    let ne = 64;
    // Sparse attention: 13 positions (inside block 3), then on with a top-k of 4 blocks.
    let d = QsaDims {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 64,
        eps: 1e-6,
        rope: Rope {
            n_dims: 32,
            freq_base: 10000.0,
            sections: [6, 5, 5, 0],
            interleaved: true,
        },
        idx_n_head: 2,
        idx_head_dim: 32,
        kpool: 4,
        top_k: 16,
    };
    let (qd, kvd, ihd) = (d.q_dim(), d.kv_dim(), d.idx_head_dim);
    let data: Vec<Vec<u8>> = [
        (ne * 2 * qd, 0.2),
        (ne * kvd, 0.2),
        (ne * kvd, 0.2),
        (d.head_dim, 1.0),
        (d.head_dim, 1.0),
        (qd * ne, 0.1),
        (ne * d.idx_n_head * ihd, 0.2),
        (ne * ihd, 0.2),
        (ihd, 1.0),
        (ihd, 1.0),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(len, s))| bytes(len, 100 + i as u32, s))
    .collect();
    let v = QsaViews {
        q: view("q", &data[0], [ne, 2 * qd, 1]),
        k: view("k", &data[1], [ne, kvd, 1]),
        v: view("v", &data[2], [ne, kvd, 1]),
        q_norm: view("qn", &data[3], [d.head_dim, 1, 1]),
        k_norm: view("kn", &data[4], [d.head_dim, 1, 1]),
        o: view("o", &data[5], [qd, ne, 1]),
        idx_q: view("iq", &data[6], [ne, d.idx_n_head * ihd, 1]),
        idx_k: view("ik", &data[7], [ne, ihd, 1]),
        idx_q_norm: view("iqn", &data[8], [ihd, 1, 1]),
        idx_k_norm: view("ikn", &data[9], [ihd, 1, 1]),
    };
    let w = b.prepare_attention(&d, &v).unwrap();
    let prefix = [(7, 1), (6, 2), (40, 3)];
    let detour = [(9, 4), (1, 5), (1, 6)];
    let after = [(3, 7), (1, 8), (1, 9), (20, 10), (1, 11)];
    let mut a = b.new_attention_state(&d).unwrap();
    attend(b, &d, &w, &mut a, &prefix[..2], ne);
    let m13 = b.mark_attention(&d, &a).unwrap();
    attend(b, &d, &w, &mut a, &prefix[2..], ne);
    let m53 = b.mark_attention(&d, &a).unwrap();
    assert_eq!((m13.len, m13.raw.len(), m53.len), (13, ihd, 53));
    attend(b, &d, &w, &mut a, &detour, ne);
    b.rewind_attention(&d, &mut a, &m53).unwrap();
    let got = attend(b, &d, &w, &mut a, &after, ne);
    let mut f = b.new_attention_state(&d).unwrap();
    attend(b, &d, &w, &mut f, &prefix, ne);
    let want = attend(b, &d, &w, &mut f, &after, ne);
    assert_eq!(got, want, "{what}: attention after rewind to 53");
    // Further back, to a mark inside a block.
    b.rewind_attention(&d, &mut a, &m13).unwrap();
    let got = attend(b, &d, &w, &mut a, &after, ne);
    let mut f = b.new_attention_state(&d).unwrap();
    attend(b, &d, &w, &mut f, &prefix[..2], ne);
    let want = attend(b, &d, &w, &mut f, &after, ne);
    assert_eq!(got, want, "{what}: attention after rewind to 13");
    // 13 + 26 positions now: the mark at 53 is past the end.
    assert!(b.rewind_attention(&d, &mut a, &m53).is_err());

    // Export / import: a prefix of 12 rows (3 blocks) copied into other sequences, in one piece
    // and in two, then the same batches on both = the same outputs, bit for bit.
    let pre = [(7, 21), (5, 22)];
    let mut src = b.new_attention_state(&d).unwrap();
    attend(b, &d, &w, &mut src, &pre, ne);
    assert!(
        b.export_attention(&d, &src, 0, 13).is_err(),
        "{what}: unaligned"
    );
    let whole = b.export_attention(&d, &src, 0, 12).unwrap();
    let (lo, hi) = (
        b.export_attention(&d, &src, 0, 8).unwrap(),
        b.export_attention(&d, &src, 8, 12).unwrap(),
    );
    let want = attend(b, &d, &w, &mut src, &after, ne);
    let mut c1 = b.new_attention_state(&d).unwrap();
    b.import_attention(&d, &mut c1, 0, &whole).unwrap();
    let mut c2 = b.new_attention_state(&d).unwrap();
    b.import_attention(&d, &mut c2, 0, &lo).unwrap();
    assert!(
        b.import_attention(&d, &mut c2, 0, &hi).is_err(),
        "{what}: wrong position"
    );
    b.import_attention(&d, &mut c2, 8, &hi).unwrap();
    // A whole sequence of 13 positions (a block incomplete): exported at its length, the
    // copy goes on exactly like the original.
    let mut full = b.new_attention_state(&d).unwrap();
    attend(b, &d, &w, &mut full, &[(7, 21), (6, 23)], ne);
    assert!(b.export_attention(&d, &full, 0, 12).is_ok());
    assert!(
        b.export_attention(&d, &full, 0, 11).is_err(),
        "{what}: unaligned, not the end"
    );
    let blob = b.export_attention(&d, &full, 0, 13).unwrap();
    let mut copy = b.new_attention_state(&d).unwrap();
    b.import_attention(&d, &mut copy, 0, &blob).unwrap();
    let want_full = attend(b, &d, &w, &mut full, &after, ne);
    assert_eq!(
        attend(b, &d, &w, &mut copy, &after, ne),
        want_full,
        "{what}: attention after an import of 13 rows"
    );
    for (c, name) in [(&mut c1, "whole"), (&mut c2, "two parts")] {
        let got = attend(b, &d, &w, c, &after, ne);
        assert_eq!(got, want, "{what}: attention after import ({name})");
    }

    // DeltaNet: the whole state is copied.
    let dd = DeltaNetDims {
        n_k_heads: 2,
        n_v_heads: 4,
        head_dim: 64,
        conv_kernel: 4,
        eps: 1e-6,
    };
    let (ch, vd) = (dd.conv_channels(), dd.v_dim());
    let qkvz = bytes(ne * (ch + vd), 1, 0.15);
    let ba = bytes(ne * 2 * dd.n_v_heads, 2, 0.3);
    let conv = bytes(dd.conv_kernel * ch, 3, 0.5);
    let dt = bytes(dd.n_v_heads, 4, 0.5);
    let aa: Vec<u8> = vals(dd.n_v_heads, 5, 1.0)
        .iter()
        .flat_map(|v| (-(v.abs() + 0.1)).to_le_bytes())
        .collect();
    let norm = bytes(dd.head_dim, 6, 1.0);
    let out = bytes(vd * ne, 7, 0.1);
    let dv = DeltaNetViews {
        qkvz: view("qkvz", &qkvz, [ne, ch + vd, 1]),
        beta_alpha: view("ba", &ba, [ne, 2 * dd.n_v_heads, 1]),
        conv1d: view("conv", &conv, [dd.conv_kernel, ch, 1]),
        dt_bias: view("dt", &dt, [dd.n_v_heads, 1, 1]),
        a: view("a", &aa, [dd.n_v_heads, 1, 1]),
        norm: view("norm", &norm, [dd.head_dim, 1, 1]),
        out: view("out", &out, [vd, ne, 1]),
    };
    let dw = b.prepare_delta_net(&dd, &dv).unwrap();
    let run = |s: &mut B::DeltaNetState, batches: &[(usize, u32)]| -> Vec<Vec<f32>> {
        batches
            .iter()
            .map(|&(n, seed)| {
                let mut x = b.alloc(n * ne).unwrap();
                b.upload(&vals(n * ne, seed, 1.0), &mut x).unwrap();
                let mut y = b.alloc(n * ne).unwrap();
                b.delta_net(&dd, &dw, &x, s, &mut y, n).unwrap();
                let mut h = vec![0.0f32; n * ne];
                b.download(&y, &mut h).unwrap();
                h
            })
            .collect()
    };
    let mut s = b.new_delta_net_state(&dd).unwrap();
    run(&mut s, &prefix);
    let cp = b.save_delta_net(&s).unwrap();
    run(&mut s, &detour);
    b.load_delta_net(&mut s, &cp).unwrap();
    let got = run(&mut s, &after);
    let mut f = b.new_delta_net_state(&dd).unwrap();
    run(&mut f, &prefix);
    assert_eq!(got, run(&mut f, &after), "{what}: DeltaNet after load");
    assert!(b.load_delta_net(&mut s, &cp[1..]).is_err());

    // Engram: the token window and the conv history.
    let p = EngramParams {
        n_embd: 64,
        count: 4,
        eps: 1e-6,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 32,
        conv_kernel: 4,
        eos: 2,
        multipliers: vec![1_000_003, 998_244_353, 1_000_000_007],
        offsets: vec![0, 250, 500, 750],
        vocab_sizes: vec![250, 241, 239, 233],
    };
    let (ew, enh, ehd) = (p.width(), p.n_heads(), p.head_dim);
    let table = bytes(1000 * ehd, 1, 1.0);
    let key = bytes(enh * ehd * ew, 2, 0.1);
    let value = bytes(enh * ehd * ne, 3, 0.1);
    let (nk, nq, ncv) = (bytes(ew, 4, 1.0), bytes(ew, 5, 1.0), bytes(ew, 6, 1.0));
    let econv = bytes(p.conv_kernel * ew, 7, 0.5);
    let ev = EngramViews {
        table: view("table", &table, [ehd, 1000, 1]),
        key: view("key", &key, [enh * ehd, ew, 1]),
        value: view("value", &value, [enh * ehd, ne, 1]),
        norm_key: view("nk", &nk, [ew, 1, 1]),
        norm_query: view("nq", &nq, [ew, 1, 1]),
        norm_conv: view("nc", &ncv, [ew, 1, 1]),
        conv1d: view("conv", &econv, [p.conv_kernel, ew, 1]),
    };
    let eww = b.prepare_engram(&p, &ev).unwrap();
    let erun = |s: &mut B::EngramState, toks: &[&[u32]]| -> Vec<Vec<f32>> {
        toks.iter()
            .enumerate()
            .map(|(i, t)| {
                let n = t.len();
                let mut r = b.alloc(n * ew).unwrap();
                b.upload(&vals(n * ew, 60 + i as u32, 1.0), &mut r).unwrap();
                b.engram(&p, &eww, t, s, &mut r).unwrap();
                let mut h = vec![0.0f32; n * ew];
                b.download(&r, &mut h).unwrap();
                h
            })
            .collect()
    };
    let pre: [&[u32]; 2] = [&[5, 9, 2, 17], &[4]];
    let det: [&[u32]; 1] = [&[2, 2, 8]];
    let aft: [&[u32]; 2] = [&[30, 31, 6, 7], &[11]];
    let mut s = b.new_engram_state(&p).unwrap();
    erun(&mut s, &pre);
    let cp = b.save_engram(&s).unwrap();
    erun(&mut s, &det);
    b.load_engram(&mut s, &cp).unwrap();
    let got = erun(&mut s, &aft);
    let mut f = b.new_engram_state(&p).unwrap();
    erun(&mut f, &pre);
    assert_eq!(got, erun(&mut f, &aft), "{what}: Engram after load");
}

#[test]
fn rewind_matches_fresh_sequence() {
    rewind_case(&CpuBackend::new(), "cpu");
    let Some(g) = gpu() else { return };
    rewind_case(&g, "cuda f32");
    // q8_0 rows in mapped RAM with the decode block cache (dropped on rewind).
    let mut o = CudaOptions::new(1 << 30);
    (o.cache_k, o.cache_v, o.max_ctx) = (GgmlType::Q8_0, GgmlType::Q8_0, 400);
    o.exact_matvec = true;
    o.kv_host = true;
    o.kv_cache_blocks = 1024;
    rewind_case(&CudaBackend::with_options(0, o).unwrap(), "cuda q8_0 ram");
    // q4_0 rows in plain VRAM, and f16 / q8_0 in paged VRAM.
    for (k, v, paged, name) in [
        (GgmlType::Q4_0, GgmlType::Q4_0, false, "cuda q4_0"),
        (GgmlType::F16, GgmlType::Q8_0, true, "cuda f16/q8_0 paged"),
    ] {
        let mut o = CudaOptions::new(1 << 30);
        (o.cache_k, o.cache_v, o.max_ctx, o.paged_kv) = (k, v, 400, paged);
        o.exact_matvec = true;
        rewind_case(&CudaBackend::with_options(0, o).unwrap(), name);
    }
}

/// The readback through mapped memory (spin on a flag) returns what the GPU wrote. Its round
/// trip is printed, not asserted (other GPU tests run at the same time): alone on the GPU 21.6 µs
/// spinning, 9.5 µs with a blocking copy (docs/bench/2026-12-10-decode-sync.md).
#[test]
fn readback_round_trip() {
    let Some(g) = gpu() else { return };
    let (spin, copy) = g.bench_readback(2000).unwrap();
    eprintln!(
        "readback round trip: spin on mapped memory {spin:.1} µs, blocking copy {copy:.1} µs"
    );
}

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
use rustico_cuda::{CudaBackend, Device};
use rustico_gguf::GgmlType;

const TOL: f64 = 1e-5;

fn gpu() -> Option<CudaBackend> {
    if Device::count() == 0 {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(CudaBackend::new(0, 2 << 30).unwrap())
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
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (*a as f64 - *b as f64).abs())
        .fold(0f64, f64::max)
        / scale.max(f64::MIN_POSITIVE);
    eprintln!("{what}: worst {worst:.1e} (scale {scale:.2})");
    assert!(worst <= TOL, "{what}: {worst:.2e} > {TOL:.0e}");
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
    let Some(g) = gpu() else { return };
    let c = CpuBackend::new();
    let d = DeltaNetDims {
        n_k_heads: 2,
        n_v_heads: 4,
        head_dim: 64,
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
    for (i, n) in [5usize, 1, 20, 1, 3].into_iter().enumerate() {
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
    let c = CpuBackend::new();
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
    let (wc, wg) = (
        c.prepare_attention(&d, &v).unwrap(),
        g.prepare_attention(&d, &v).unwrap(),
    );
    let (mut sc, mut sg) = (
        c.new_attention_state(&d).unwrap(),
        g.new_attention_state(&d).unwrap(),
    );
    // Dense up to 19 positions (4 blocks kept + tail), sparse after; the cache grows past 256.
    let batches = [3usize, 7, 1, 1, 9, 1, 30, 1, 230, 1, 5];
    for (i, n) in batches.into_iter().enumerate() {
        let (xc, xg) = both(&g, &vals(n * ne, 40 + i as u32, 1.0));
        let mut yc = c.alloc(n * ne).unwrap();
        let mut yg = g.alloc(n * ne).unwrap();
        c.sparse_attention(&d, &wc, &xc, &mut sc, &mut yc, n)
            .unwrap();
        g.sparse_attention(&d, &wg, &xg, &mut sg, &mut yg, n)
            .unwrap();
        close(
            &format!(
                "sparse_attention batch {i} ({n} tokens, {} cached)",
                sg.len()
            ),
            &down(&g, &yg, n * ne),
            &yc,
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
    let hybrid = |slots: usize| {
        let mut o = CudaOptions::new(1 << 30);
        o.experts = ExpertPlacement::Hybrid {
            slots_per_layer: slots,
        };
        o.cpu_threads = 3;
        o.max_uploads_per_layer = 8;
        o.exact_matvec = true; // f32 products, comparable with the reference
        CudaBackend::with_options(0, o).unwrap()
    };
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

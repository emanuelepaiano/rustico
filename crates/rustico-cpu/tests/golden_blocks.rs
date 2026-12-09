//! Reference blocks vs llama.cpp activations of the real model (CPU run).
//! Prepare with `tools/act-dump/dump-m2.sh`, then
//! `RUSTICO_MODELS=… cargo test --release -p rustico-cpu --features golden -- --ignored --nocapture`.
#![cfg(feature = "golden")]

use std::path::{Path, PathBuf};

use rustico_cpu::reference::{Matrix, Rope, RopeExt, rms_norm_groups, sigmoid, silu, swiglu_ffn};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;

struct Act {
    ne: [usize; 4],
    data: Vec<f32>,
}

fn act_dir(prompt: &str) -> PathBuf {
    std::env::var("RUSTICO_ACT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/rustico/act")
        })
        .join(prompt)
}

/// A tensor of the 12-token prompt `p1`.
fn load(name: &str) -> Act {
    load_from("p1", name)
}

fn load_from(prompt: &str, name: &str) -> Act {
    let p = act_dir(prompt).join(format!("{name}.bin"));
    let b = std::fs::read(&p)
        .unwrap_or_else(|e| panic!("{}: {e} (run tools/act-dump/dump-m2.sh)", p.display()));
    assert_eq!(&b[..4], b"RXA1");
    let mut ne = [0usize; 4];
    for (i, n) in ne.iter_mut().enumerate() {
        *n = i64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap()) as usize;
    }
    let data: Vec<f32> = b[40..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(data.len(), ne.iter().product::<usize>());
    Act { ne, data }
}

fn model() -> GgufModel {
    let dir = std::env::var("RUSTICO_MODELS").expect("RUSTICO_MODELS not set");
    let p = format!("{dir}/Qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    GgufModel::open(Path::new(&p)).unwrap()
}

fn f32_vec(m: &GgufModel, name: &str) -> Vec<f32> {
    Matrix::from_model(m, name).unwrap().to_f32().unwrap()
}

/// max |a - e| / max |e| over the whole tensor; asserts it is within `tol`.
fn compare(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs() as f64));
    let diff = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
    let dot: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
    let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let rel = diff / scale;
    eprintln!(
        "{what:28} max rel diff {rel:.2e}  cosine {:.9}",
        dot / (na * nb)
    );
    assert!(rel <= tol, "{what}: max rel diff {rel:e} > {tol:e}");
}

/// What ggml feeds a Q8_0 dot product (`reference::ggml_round`).
fn q8_0_roundtrip(x: &[f32]) -> Vec<f32> {
    rustico_cpu::reference::ggml_round::q8_0(x)
}

/// What ggml feeds a K-quant dot product (`reference::ggml_round`).
fn q8_k_roundtrip(x: &[f32]) -> Vec<f32> {
    rustico_cpu::reference::ggml_round::q8_k(x)
}

#[test]
#[ignore]
fn norms_rope_swiglu_match_llama_cpp() {
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let eps = cfg.rms_eps;
    let n_embd = cfg.n_embd as usize;
    let hd = cfg.head_dim_k as usize;
    let (nh, nkv) = (cfg.n_head as usize, cfg.n_head_kv as usize);
    let hc = cfg.hyper_conn.count as usize;

    // Hyper-connection grouped RMSNorm: one norm per stream, weight over all streams.
    let x = load("hc_init#0");
    let n_tok = x.ne[2];
    let mut y = vec![0.0; x.data.len()];
    let w = f32_vec(&m, "blk.0.hc_attn_norm.weight");
    for (xt, yt) in x.data.chunks(n_embd * hc).zip(y.chunks_mut(n_embd * hc)) {
        rms_norm_groups(xt, &w, n_embd, eps, yt);
    }
    compare("hc_norm (layer 0)", &y, &load("hc_norm-0#0").data, 1e-6);

    // Q: first half of each head of the fused q+gate projection, per-head RMSNorm.
    let qf = load("Qcur_full-3#0");
    let wq = f32_vec(&m, "blk.3.attn_q_norm.weight");
    let mut q = vec![0.0; nh * hd * n_tok];
    for t in 0..n_tok {
        for h in 0..nh {
            let src = &qf.data[t * nh * 2 * hd + h * 2 * hd..][..hd];
            rms_norm_groups(src, &wq, hd, eps, &mut q[(t * nh + h) * hd..][..hd]);
        }
    }
    compare("q norm (layer 3)", &q, &load("Qcur_normed-3#0").data, 1e-6);

    let kr = load("Kcur-3#0");
    let mut k = vec![0.0; kr.data.len()];
    rms_norm_groups(
        &kr.data,
        &f32_vec(&m, "blk.3.attn_k_norm.weight"),
        hd,
        eps,
        &mut k,
    );
    compare("k norm (layer 3)", &k, &load("Kcur_normed-3#0").data, 1e-6);

    // IMRoPE on q and k with text positions.
    let rope = Rope {
        n_dims: cfg.rope.n_dims as usize,
        freq_base: cfg.rope.freq_base,
        sections: cfg.rope.sections,
        interleaved: true,
    };
    let mut cache = Vec::new();
    let mut q = load("Qcur_normed-3#0").data;
    let mut k = load("Kcur_normed-3#0").data;
    for t in 0..n_tok {
        let p = t as i32;
        rope.cache([p, p, p, 0], &mut cache);
        rope.apply(&mut q[t * nh * hd..(t + 1) * nh * hd], hd, &cache);
        rope.apply(&mut k[t * nkv * hd..(t + 1) * nkv * hd], hd, &cache);
    }
    compare("q rope (layer 3)", &q, &load("Qcur-3#0").data, 1e-5);
    compare("k rope (layer 3)", &k, &load("Kcur-3#1").data, 1e-5);

    // Shared-expert SwiGLU FFN and its sigmoid gate on the layer-0 FFN input.
    let x = load("hc_mixed-0#1");
    let mx = |n: &str| Matrix::from_model(&m, &format!("blk.0.{n}.weight")).unwrap();
    let (up, gate, down) = (
        mx("ffn_up_shexp"),
        mx("ffn_gate_shexp"),
        mx("ffn_down_shexp"),
    );
    let gate_inp = mx("ffn_gate_inp_shexp");
    let mut ffn = vec![0.0; n_embd * n_tok];
    let mut sg = vec![0.0; n_tok];
    for t in 0..n_tok {
        let xt = &x.data[t * n_embd..(t + 1) * n_embd];
        swiglu_ffn(
            xt,
            &up,
            &gate,
            &down,
            &mut ffn[t * n_embd..(t + 1) * n_embd],
        )
        .unwrap();
        gate_inp.matvec(xt, &mut sg[t..t + 1]).unwrap();
    }
    compare(
        "shared expert SwiGLU",
        &ffn,
        &load("ffn_shexp-0#0").data,
        2e-2,
    );
    // The 1e-2 level difference is ggml quantizing activations to Q8_0 for Q8_0 weights:
    // emulating that brings the result to rounding level.
    let mut emu = vec![0.0; n_embd * n_tok];
    let (mut u, mut g) = (vec![0.0; up.rows], vec![0.0; gate.rows]);
    for t in 0..n_tok {
        let xq = q8_0_roundtrip(&x.data[t * n_embd..(t + 1) * n_embd]);
        up.matvec(&xq, &mut u).unwrap();
        gate.matvec(&xq, &mut g).unwrap();
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        down.matvec(&q8_0_roundtrip(&h), &mut emu[t * n_embd..(t + 1) * n_embd])
            .unwrap();
    }
    compare(
        "SwiGLU, ggml Q8_0 emulated",
        &emu,
        &load("ffn_shexp-0#0").data,
        1e-4,
    );
    compare(
        "shared expert gate",
        &sg,
        &load("shared_expert_gate-0#0").data,
        1e-5,
    );
    let gated: Vec<f32> = ffn
        .chunks(n_embd)
        .zip(&sg)
        .flat_map(|(r, &g)| r.iter().map(move |v| v * sigmoid(g)))
        .collect();
    compare(
        "shared expert gated",
        &gated,
        &load("ffn_shexp_gated-0#0").data,
        2e-2,
    );
}

#[test]
#[ignore]
fn deltanet_matches_llama_cpp() {
    use rustico_cpu::reference::deltanet::*;
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = DeltaNetDims {
        n_k_heads: cfg.ssm.group_count as usize,
        n_v_heads: cfg.ssm.time_step_rank as usize,
        head_dim: cfg.ssm.state_size as usize,
        conv_kernel: cfg.ssm.conv_kernel as usize,
        eps: cfg.rms_eps,
    };
    let w = DeltaNetWeights::from_model(&m, 0, &d).unwrap();
    let n_embd = cfg.n_embd as usize;
    let (ch, nv, hd) = (d.conv_channels(), d.n_v_heads, d.head_dim);

    // Each stage starts from llama.cpp's own input to that stage, so errors do not compound.
    let qkvz = load("linear_attn_qkvz-0#0");
    let n_tok = qkvz.ne[1];
    let nz = qkvz.ne[0];
    let tok = |a: &Act, t: usize| -> Vec<f32> {
        let n = a.data.len() / n_tok;
        a.data[t * n..(t + 1) * n].to_vec()
    };

    let mut st = DeltaNetState::new(&d);
    let mut conv = vec![0.0; ch * n_tok];
    for t in 0..n_tok {
        let x = tok(&qkvz, t);
        conv_step(
            &x[..ch],
            &w.conv1d,
            d.conv_kernel,
            &mut st.conv,
            &mut conv[t * ch..(t + 1) * ch],
        );
    }
    compare("conv (raw)", &conv, &load("conv_output_raw-0#0").data, 1e-6);

    let ba = load("beta_alpha-0#0");
    let (mut g_all, mut b_all) = (Vec::new(), Vec::new());
    for t in 0..n_tok {
        let (g, b) = gate_beta(&tok(&ba, t), &w, nv);
        g_all.extend(g);
        b_all.extend(b);
    }
    compare("gate g", &g_all, &load("gate-0#0").data, 1e-6);
    compare("beta", &b_all, &load("beta_sigmoid-0#0").data, 1e-6);

    let silu_out = load("conv_output_silu-0#0");
    let (mut q_all, mut k_all) = (Vec::new(), Vec::new());
    for t in 0..n_tok {
        let mut x = tok(&silu_out, t);
        for h in x[..2 * d.qk_dim()].chunks_mut(hd) {
            l2_norm(h, d.eps);
        }
        q_all.extend_from_slice(&x[..d.qk_dim()]);
        k_all.extend_from_slice(&x[d.qk_dim()..2 * d.qk_dim()]);
    }
    compare("q L2 norm", &q_all, &load("q_conv_predelta-0#0").data, 1e-6);
    compare("k L2 norm", &k_all, &load("k_conv_predelta-0#0").data, 1e-6);

    let (q, k) = (load("q_conv_predelta-0#0"), load("k_conv_predelta-0#0"));
    let mut ssm = vec![0.0; nv * hd * hd];
    let mut o = vec![0.0; nv * hd * n_tok];
    for t in 0..n_tok {
        let v = &tok(&silu_out, t)[2 * d.qk_dim()..];
        delta_step(
            &d,
            &DeltaInputs {
                q: &tok(&q, t),
                k: &tok(&k, t),
                v,
                g: &g_all[t * nv..(t + 1) * nv],
                beta: &b_all[t * nv..(t + 1) * nv],
            },
            &mut ssm,
            &mut o[t * nv * hd..(t + 1) * nv * hd],
        );
    }
    compare("delta output", &o, &load("attn_output-0#0").data, 1e-5);
    compare(
        "delta state after prompt",
        &ssm,
        &load("new_state-0#0").data,
        1e-5,
    );

    let ao = load("attn_output-0#0");
    let mut fo = vec![0.0; d.v_dim() * n_tok];
    for t in 0..n_tok {
        let z = &tok(&qkvz, t)[ch..nz];
        norm_gated(
            &tok(&ao, t),
            z,
            &w.norm,
            hd,
            d.eps,
            &mut fo[t * d.v_dim()..(t + 1) * d.v_dim()],
        );
    }
    compare("gated norm", &fo, &load("final_output-0#0").data, 1e-6);

    let fin = load("final_output-0#0");
    let mut y = vec![0.0; n_embd * n_tok];
    for t in 0..n_tok {
        w.out
            .matvec(&tok(&fin, t), &mut y[t * n_embd..(t + 1) * n_embd])
            .unwrap();
    }
    compare(
        "out projection (Q6_K)",
        &y,
        &load("linear_attn_out-0#0").data,
        2e-2,
    );
    for t in 0..n_tok {
        let xq = q8_k_roundtrip(&tok(&fin, t));
        w.out
            .matvec(&xq, &mut y[t * n_embd..(t + 1) * n_embd])
            .unwrap();
    }
    compare(
        "out proj., ggml Q8_K emulated",
        &y,
        &load("linear_attn_out-0#0").data,
        1e-4,
    );

    // End to end from the layer input, with the recurrent state carried token by token.
    let x = load("hc_mixed-0#0");
    let mut st = DeltaNetState::new(&d);
    let mut y = vec![0.0; n_embd * n_tok];
    for t in 0..n_tok {
        forward_token(
            &d,
            &w,
            &tok(&x, t),
            &mut st,
            &mut y[t * n_embd..(t + 1) * n_embd],
        )
        .unwrap();
    }
    compare(
        "layer 0 end to end",
        &y,
        &load("linear_attn_out-0#0").data,
        5e-2,
    );
    compare(
        "state end to end",
        &st.ssm,
        &load("new_state-0#0").data,
        5e-2,
    );
}

/// What ggml feeds a BF16 dot product (`reference::ggml_round`).
fn bf16_roundtrip(x: &[f32]) -> Vec<f32> {
    rustico_cpu::reference::ggml_round::bf16(x)
}

fn qsa_setup(m: &GgufModel) -> (rustico_cpu::reference::qsa::QsaDims, ModelConfig) {
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = rustico_cpu::reference::qsa::QsaDims {
        n_head: cfg.n_head as usize,
        n_head_kv: cfg.n_head_kv as usize,
        head_dim: cfg.head_dim_k as usize,
        eps: cfg.rms_eps,
        rope: Rope {
            n_dims: cfg.rope.n_dims as usize,
            freq_base: cfg.rope.freq_base,
            sections: cfg.rope.sections,
            interleaved: true,
        },
        idx_n_head: cfg.indexer.n_head as usize,
        idx_head_dim: cfg.indexer.head_dim as usize,
        kpool: cfg.indexer.kpool as usize,
        top_k: cfg.indexer.top_k as usize,
    };
    (d, cfg)
}

/// Row `t` of a tensor whose last used dimension is the token.
fn row(a: &Act, n_tok: usize, t: usize) -> &[f32] {
    let n = a.data.len() / n_tok;
    &a.data[t * n..(t + 1) * n]
}

/// Indexer, selection and masked attention of layer 3, each from llama.cpp's own inputs.
fn qsa_stages(prompt: &str, d: &rustico_cpu::reference::qsa::QsaDims) -> usize {
    use rustico_cpu::reference::qsa::*;
    let l = |n: &str| load_from(prompt, n);
    let raw = l("indexer_k_raw-3#0");
    let n_tok = raw.ne[1];
    let ihd = d.idx_head_dim;
    let n_blocks = n_tok / d.kpool;
    eprintln!("-- {prompt}: {n_tok} tokens, {n_blocks} complete blocks");

    // Pooled keys: ggml pools only the blocks this ubatch completes (all of them here).
    let m = model();
    let norm = f32_vec(&m, "blk.3.indexer.k_norm.weight");
    let mut pooled = vec![0.0; n_blocks * ihd];
    for (b, out) in pooled.chunks_mut(ihd).enumerate() {
        pool_key(
            d,
            &raw.data[b * d.kpool * ihd..],
            &norm,
            (b * d.kpool) as i32,
            out,
        );
    }
    let gk = l("indexer_k-3#0");
    compare("pooled keys", &pooled, &gk.data[..n_blocks * ihd], 1e-6);

    // Block scores of the visible blocks, from ggml's query and pooled keys.
    let iq = l("indexer_q-3#0");
    let gs = l("indexer_score-3#0");
    let n_pool = gs.ne[0];
    let (mut got, mut want) = (Vec::new(), Vec::new());
    let mut all_scores = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let nv = (t + 1) / d.kpool;
        let s = block_scores(d, row(&iq, n_tok, t), &gk.data, nv);
        let g = &gs.data[t * n_pool..(t + 1) * n_pool];
        assert!(
            g[nv..].iter().all(|v| *v == f32::NEG_INFINITY),
            "{prompt} t={t}: visibility"
        );
        got.extend_from_slice(&s);
        want.extend_from_slice(&g[..nv]);
        all_scores.push(g[..nv].to_vec());
    }
    compare("block scores", &got, &want, 1e-6);

    // Selection from ggml's scores: same block set as ggml's top_k (live picks only).
    let gt = l("indexer_top_k-3#0");
    let n_top = gt.ne[0];
    let mut cells_all = Vec::with_capacity(n_tok);
    let mut differ = 0;
    let mut sparse = 0;
    for (t, sc) in all_scores.iter().enumerate() {
        let cells = select_positions(d, t, sc);
        let mut mine: Vec<usize> = cells[..cells.len() - (t + 1) % d.kpool]
            .iter()
            .step_by(d.kpool)
            .map(|c| c / d.kpool)
            .collect();
        let mut theirs: Vec<usize> = gt.data[t * n_top..(t + 1) * n_top]
            .iter()
            .map(|&b| b as usize)
            .filter(|&b| b < sc.len())
            .collect();
        mine.sort_unstable();
        theirs.sort_unstable();
        if sc.len() > d.top_k / d.kpool {
            sparse += 1;
        }
        if mine != theirs {
            // Only a tie at the cut may differ; the kept scores must then be the same multiset.
            let mut a: Vec<f32> = mine.iter().map(|&b| sc[b]).collect();
            let mut b: Vec<f32> = theirs.iter().map(|&b| sc[b]).collect();
            a.sort_by(f32::total_cmp);
            b.sort_by(f32::total_cmp);
            assert_eq!(a, b, "{prompt} t={t}: selection");
            differ += 1;
        }
        cells_all.push(cells);
    }
    eprintln!("selection: {sparse} tokens sparse, {differ} differ only by tied blocks");

    // Attention over the selection, with ggml's rotated q, k and v.
    let (q, k, v) = (l("Qcur-3#0"), l("Kcur-3#1"), l("Vcur-3#0"));
    let cache = QsaCache {
        k: k.data,
        v: v.data,
        len: n_tok,
        ..Default::default()
    };
    let qd = d.q_dim();
    let mut o = vec![0.0f32; qd * n_tok];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = n_tok.div_ceil(threads);
    std::thread::scope(|sc| {
        for (i, chunk) in o.chunks_mut(per * qd).enumerate() {
            let (q, cache, cells_all) = (&q, &cache, &cells_all);
            sc.spawn(move || {
                for (j, out) in chunk.chunks_mut(qd).enumerate() {
                    let t = i * per + j;
                    attend(d, row(q, n_tok, t), cache, &cells_all[t], out);
                }
            });
        }
    });
    compare("sparse attention", &o, &l("attn_pregate-3#0").data, 1e-5);
    if sparse > 0 {
        // The selection matters: dense causal attention misses llama.cpp on the last token.
        let t = n_tok - 1;
        let all: Vec<usize> = (0..n_tok).collect();
        let mut dense = vec![0.0; qd];
        attend(d, row(&q, n_tok, t), &cache, &all, &mut dense);
        let want = &o[t * qd..(t + 1) * qd];
        let diff = dense
            .iter()
            .zip(want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "dense instead of sparse, last token: max rel diff {:.2e}",
            diff / scale
        );
        assert!(diff / scale > 1e-3);
    }
    differ
}

#[test]
#[ignore]
fn qsa_matches_llama_cpp() {
    use rustico_cpu::reference::qsa::*;
    let m = model();
    let (d, cfg) = qsa_setup(&m);
    let w = QsaWeights::from_model(&m, 3, &d).unwrap();
    let n_embd = cfg.n_embd as usize;

    // Projections of the 12-token prompt, emulating ggml's activation rounding.
    let x = load("hc_mixed-3#0");
    let n_tok = x.ne[1];
    let proj = |mat: &Matrix, bf16: bool| -> Vec<f32> {
        let mut y = vec![0.0; mat.rows * n_tok];
        for t in 0..n_tok {
            let xt = row(&x, n_tok, t);
            let xq = if bf16 {
                bf16_roundtrip(xt)
            } else {
                q8_k_roundtrip(xt)
            };
            mat.matvec(&xq, &mut y[t * mat.rows..(t + 1) * mat.rows])
                .unwrap();
        }
        y
    };
    compare(
        "q|gate proj. (IQ4_XS)",
        &proj(&w.q, false),
        &load("Qcur_full-3#0").data,
        1e-4,
    );
    compare(
        "k proj. (BF16)",
        &proj(&w.k, true),
        &load("Kcur-3#0").data,
        1e-5,
    );
    compare(
        "v proj. (BF16)",
        &proj(&w.v, true),
        &load("Vcur-3#0").data,
        1e-5,
    );
    compare(
        "indexer k proj.",
        &proj(&w.idx_k, true),
        &load("indexer_k_raw-3#0").data,
        1e-5,
    );

    qsa_stages("p1", &d);
    let differ = qsa_stages("p2", &d);
    assert!(differ < 8, "too many tie differences: {differ}");

    // Gate and output projection from ggml's attention output.
    let pre = load("attn_pregate-3#0");
    let qf = load("Qcur_full-3#0");
    let hd = d.head_dim;
    let mut y = vec![0.0; n_embd * n_tok];
    for t in 0..n_tok {
        let g = row(&qf, n_tok, t);
        let gated: Vec<f32> = row(&pre, n_tok, t)
            .iter()
            .enumerate()
            .map(|(i, &o)| o * sigmoid(g[(i / hd) * 2 * hd + hd + i % hd]))
            .collect();
        w.o.matvec(
            &q8_k_roundtrip(&gated),
            &mut y[t * n_embd..(t + 1) * n_embd],
        )
        .unwrap();
    }
    compare(
        "gate + out proj. (Q5_K)",
        &y,
        &load("attn_output-3#0").data,
        1e-4,
    );

    // End to end, one token at a time with the cache.
    let mut cache = QsaCache::default();
    let mut y = vec![0.0; n_embd * n_tok];
    for t in 0..n_tok {
        forward_token(
            &d,
            &w,
            row(&x, n_tok, t),
            &mut cache,
            &mut y[t * n_embd..(t + 1) * n_embd],
        )
        .unwrap();
    }
    compare(
        "layer 3 end to end",
        &y,
        &load("attn_output-3#0").data,
        5e-2,
    );
}

/// Hyper-connection mixers and combines of layers 0 and 3 and the final mixer; each stage from
/// llama.cpp's own inputs, matmul activations rounded as ggml does (Q8_0 or bf16).
#[test]
#[ignore]
fn hyper_connections_match_llama_cpp() {
    use rustico_cpu::reference::hc::*;
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = HcDims {
        n_embd: cfg.n_embd as usize,
        count: cfg.hyper_conn.count as usize,
        low_rank: cfg.hyper_conn.low_rank as usize,
        eps: cfg.rms_eps,
    };
    let (n, wd) = (d.n_embd, d.width());
    let emb = load("model.input_embed#0");
    let n_tok = emb.ne[1];
    let mut init_all = Vec::new();
    for t in 0..n_tok {
        init_all.extend(init(&d, row(&emb, n_tok, t)));
    }
    compare("hc_init", &init_all, &load("hc_init#0").data, 0.0);

    // Stages of one mixer; returns the inject logits (count per token), if any.
    let check_mix = |w: &HcMixWeights, res: &Act, tag: &str, sfx: &str| -> Vec<f32> {
        let round = |x: &[f32], ty: rustico_gguf::GgmlType| {
            if ty == rustico_gguf::GgmlType::BF16 {
                bf16_roundtrip(x)
            } else {
                q8_0_roundtrip(x)
            }
        };
        let (gn, gg) = (
            load(&format!("hc_norm{sfx}")),
            load(&format!("hc_gate{sfx}")),
        );
        let mut xn = vec![0.0; wd * n_tok];
        let mut gate = vec![0.0; wd * n_tok];
        let mut mixed = vec![0.0; n * n_tok];
        let mut mixed_plain = vec![0.0; n * n_tok];
        let mut inject = Vec::new();
        for t in 0..n_tok {
            norm_streams(
                &d,
                &w.norm,
                row(res, n_tok, t),
                &mut xn[t * wd..(t + 1) * wd],
            );
            let mut lo = vec![0.0; w.down.rows];
            w.down
                .matvec(&round(row(&gn, n_tok, t), w.down.ty), &mut lo)
                .unwrap();
            let lo: Vec<f32> = lo.iter().map(|v| v * (1.0 / d.count as f32)).collect();
            inject.extend_from_slice(&lo[d.low_rank..]);
            let lo: Vec<f32> = lo[..d.low_rank].iter().map(|&v| silu(v)).collect();
            w.up.matvec(&round(&lo, w.up.ty), &mut gate[t * wd..(t + 1) * wd])
                .unwrap();
            gated_mean(
                &d,
                row(&gn, n_tok, t),
                row(&gg, n_tok, t),
                &mut mixed[t * n..(t + 1) * n],
            );
            mix(
                &d,
                w,
                row(res, n_tok, t),
                &mut mixed_plain[t * n..(t + 1) * n],
            )
            .unwrap();
        }
        let gm = load(&format!(
            "{}{sfx}",
            if !sfx.starts_with('-') {
                "result_norm"
            } else {
                "hc_mixed"
            }
        ));
        compare(&format!("{tag} norm"), &xn, &gn.data, 1e-6);
        // f32-ulp agreement, except where one low-rank value lands on the other side of a Q8_0
        // rounding step (L0 ffn: one token of 12, 1.4e-5).
        compare(&format!("{tag} gate"), &gate, &gg.data, 5e-5);
        compare(&format!("{tag} mixed"), &mixed, &gm.data, 1e-6);
        compare(
            &format!("{tag} mix end to end"),
            &mixed_plain,
            &gm.data,
            5e-2,
        );
        inject
    };
    let check_combine = |tag: &str, res: &Act, out: &Act, inject: &[f32], want: &Act| -> Act {
        let mut r = res.data.clone();
        for t in 0..n_tok {
            combine(
                &d,
                &mut r[t * wd..(t + 1) * wd],
                row(out, n_tok, t),
                &inject[t * d.count..][..d.count],
            );
        }
        compare(tag, &r, &want.data, 1e-5);
        Act {
            ne: res.ne,
            data: r,
        }
    };

    for (il, input, attn_out) in [
        (0, "hc_init#0", "linear_attn_out-0#0"),
        (3, "l_last-2#0", "attn_output-3#0"),
    ] {
        let wa = HcMixWeights::from_model(&m, &format!("blk.{il}.hc_attn"), &d).unwrap();
        let wf = HcMixWeights::from_model(&m, &format!("blk.{il}.hc_ffn"), &d).unwrap();
        let res = load(input);
        let inj = check_mix(&wa, &res, &format!("L{il} attn"), &format!("-{il}#0"));
        let want = load(&format!("hc_combine-{il}#0"));
        check_combine(
            &format!("L{il} attn combine"),
            &res,
            &load(attn_out),
            &inj,
            &want,
        );
        // The FFN mixer starts from llama.cpp's combine, so differences do not compound.
        let res = want;
        let inj = check_mix(&wf, &res, &format!("L{il} ffn"), &format!("-{il}#1"));
        check_combine(
            &format!("L{il} ffn combine"),
            &res,
            &load(&format!("ffn_out-{il}#0")),
            &inj,
            &load(&format!("l_last-{il}#0")),
        );
    }

    let last = format!("l_last-{}#0", cfg.n_layer() - 1);
    let wh = HcMixWeights::from_model(&m, "output_hc", &d).unwrap();
    assert!(!wh.has_inject(&d));
    let inj = check_mix(&wh, &load(&last), "final", "#0");
    assert!(inj.is_empty());
}

fn load_tokens(prompt: &str) -> Vec<u32> {
    let b = std::fs::read(act_dir(prompt).join("tokens.bin")).unwrap();
    assert_eq!(&b[..4], b"RXT1");
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let toks: Vec<u32> = b[8..]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
        .collect();
    assert_eq!(toks.len(), n);
    toks
}

/// Engram on layer 1: p1 (plain), p3 (EOS tokens reset the n-gram window), p2 (lookup only,
/// 3177 tokens). Each stage from llama.cpp's own inputs; BF16 matmul activations rounded to bf16.
#[test]
#[ignore]
fn engram_matches_llama_cpp() {
    use rustico_cpu::reference::{engram::*, hc};
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let e = cfg.engram.as_ref().expect("model without Engram");
    let il = e.layer as usize;
    let p = EngramParams {
        n_embd: cfg.n_embd as usize,
        count: cfg.hyper_conn.count as usize,
        eps: cfg.rms_eps,
        ngram_size: e.ngram_size as usize,
        heads_per_ngram: e.heads_per_ngram as usize,
        head_dim: e.head_dim as usize,
        conv_kernel: e.conv_kernel as usize,
        eos: e.eos_token_id,
        multipliers: e.layer_multipliers.clone(),
        offsets: e.head_offsets.clone(),
        vocab_sizes: e.head_vocab_sizes.clone(),
    };
    let w = EngramWeights::from_model(&m, il, &p).unwrap();
    let hd = hc::HcDims {
        n_embd: p.n_embd,
        count: p.count,
        low_rank: cfg.hyper_conn.low_rank as usize,
        eps: p.eps,
    };
    let hc_norm = f32_vec(&m, &format!("blk.{il}.hc_attn_norm.weight"));
    let (n, wd) = (p.n_embd, p.width());
    let emb_dim = p.n_heads() * p.head_dim;

    let lookup = |prompt: &str| -> Vec<f32> {
        let toks = load_tokens(prompt);
        let mut st = EngramState::new(&p);
        let mut emb = vec![0.0; emb_dim * toks.len()];
        for (t, &tok) in toks.iter().enumerate() {
            let rows = hash_rows(&p, tok, &st.prev);
            st.prev.rotate_right(1);
            st.prev[0] = Some(tok);
            gather(&w, &rows, &mut emb[t * emb_dim..(t + 1) * emb_dim]).unwrap();
        }
        let eos = toks.iter().filter(|&&t| t == p.eos).count();
        eprintln!("-- {prompt}: {} tokens, {eos} Engram EOS", toks.len());
        compare(
            "n-gram hash + lookup",
            &emb,
            &load_from(prompt, "ple_embd#0").data,
            0.0,
        );
        emb
    };
    lookup("p2");

    for prompt in ["p1", "p3"] {
        let l = |name: &str| load_from(prompt, name);
        let emb = lookup(prompt);
        let toks = load_tokens(prompt);
        let n_tok = toks.len();
        let res = l(&format!("l_last-{}#0", il - 1));
        let (gg, gv, gc) = (
            l(&format!("ple_gate-{il}#0")),
            l(&format!("ple_gated_value-{il}#0")),
            l(&format!("ple_conv_out-{il}#0")),
        );

        let (mut gate, mut gated, mut conv, mut normed_res) = (
            Vec::new(),
            vec![0.0; wd * n_tok],
            vec![0.0; wd * n_tok],
            vec![0.0; wd * n_tok],
        );
        let mut hist = vec![0.0; wd * p.history()];
        for t in 0..n_tok {
            let eb = bf16_roundtrip(&emb[t * emb_dim..(t + 1) * emb_dim]);
            let mut key = vec![0.0; wd];
            w.key.matvec(&eb, &mut key).unwrap();
            let mut value = vec![0.0; n];
            w.value.matvec(&eb, &mut value).unwrap();
            gate.extend(gates(&p, &w, &key, row(&res, n_tok, t)));
            // gated value from llama.cpp's gates
            let g = row(&gg, n_tok, t);
            for s in 0..p.count {
                for i in 0..n {
                    gated[t * wd + s * n + i] = value[i] * g[s];
                }
            }
            // conv from llama.cpp's gated value; the BF16 conv weights round the input too
            let gvt = row(&gv, n_tok, t);
            let mut normed = vec![0.0; wd];
            for s in 0..p.count {
                let r = s * n..(s + 1) * n;
                rustico_cpu::reference::rms_norm(
                    &gvt[r.clone()],
                    Some(&w.norm_conv[r.clone()]),
                    p.eps,
                    &mut normed[r],
                );
            }
            conv_step(
                &p,
                &w.conv1d,
                &mut hist,
                &bf16_roundtrip(&normed),
                &mut conv[t * wd..(t + 1) * wd],
            );
            // residual after the Engram, seen through the next mixer's per-stream norm
            let after: Vec<f32> = row(&res, n_tok, t)
                .iter()
                .zip(gvt)
                .zip(row(&gc, n_tok, t))
                .map(|((r, a), b)| r + (a + b))
                .collect();
            hc::norm_streams(&hd, &hc_norm, &after, &mut normed_res[t * wd..(t + 1) * wd]);
        }
        compare("gates", &gate, &gg.data, 1e-6);
        compare("gated value", &gated, &gv.data, 1e-6);
        compare("dilated conv + silu", &conv, &gc.data, 1e-6);
        let hn = l(&format!("hc_norm-{il}#0"));
        compare(
            "residual after Engram (normed)",
            &normed_res,
            &hn.data,
            1e-6,
        );

        // End to end with state, no rounding emulation.
        let mut st = EngramState::new(&p);
        let mut out = vec![0.0; wd * n_tok];
        for (t, &tok) in toks.iter().enumerate() {
            let mut r = row(&res, n_tok, t).to_vec();
            forward_token(&p, &w, tok, &mut st, &mut r).unwrap();
            hc::norm_streams(&hd, &hc_norm, &r, &mut out[t * wd..(t + 1) * wd]);
        }
        compare("Engram end to end (normed)", &out, &hn.data, 1e-2);
    }
}

/// MoE FFN of layers 0 and 3 (p1, every stage from llama.cpp's input; K/IQ matmul activations
/// rounded to Q8_K as ggml does) and the router's top-k on the 3177 tokens of p2.
#[test]
#[ignore]
fn moe_matches_llama_cpp() {
    use rustico_cpu::reference::moe::*;
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let d = MoeDims {
        n_expert: cfg.moe.n_expert as usize,
        n_used: cfg.moe.n_expert_used as usize,
    };
    let n = cfg.n_embd as usize;
    let k = d.n_used;

    // Router logits → probabilities → top-k and weights.
    let check_router = |prompt: &str, il: usize, w: &MoeWeights, full: bool| {
        let l = |name: &str| load_from(prompt, &format!("{name}-{il}#0"));
        let x = load_from(prompt, &format!("hc_mixed-{il}#1"));
        let (gl, ga) = (l("ffn_moe_logits"), l("ffn_moe_argsort"));
        let n_tok = gl.ne[1];
        let mut logits = vec![0.0; d.n_expert * n_tok];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = n_tok.div_ceil(threads);
        std::thread::scope(|sc| {
            for (i, chunk) in logits.chunks_mut(per * d.n_expert).enumerate() {
                let x = &x;
                sc.spawn(move || {
                    for (j, out) in chunk.chunks_mut(d.n_expert).enumerate() {
                        w.router.matvec(row(x, n_tok, i * per + j), out).unwrap();
                    }
                });
            }
        });
        compare(
            &format!("L{il} {prompt} router logits"),
            &logits,
            &gl.data,
            1e-5,
        );
        let (mut probs, mut weights) = (Vec::new(), Vec::new());
        let mut reordered = 0;
        for t in 0..n_tok {
            let p = softmax(row(&gl, n_tok, t));
            let (e, wt) = route(&d, &p);
            let theirs: Vec<usize> = row(&ga, n_tok, t)[..k]
                .iter()
                .map(|&v| v as usize)
                .collect();
            if e != theirs {
                // only experts with exactly equal probability may swap places
                let (mut a, mut b) = (e.clone(), theirs.clone());
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "L{il} {prompt} t={t}: top-{k}");
                let pe: Vec<f32> = e.iter().map(|&i| p[i]).collect();
                let pt: Vec<f32> = theirs.iter().map(|&i| p[i]).collect();
                assert_eq!(pe, pt, "L{il} {prompt} t={t}: order");
                reordered += 1;
            }
            probs.extend(p);
            weights.extend(wt);
        }
        eprintln!("L{il} {prompt}: top-{k} identical on {n_tok} tokens ({reordered} tie swaps)");
        if full {
            compare(
                &format!("L{il} softmax"),
                &probs,
                &l("ffn_moe_probs").data,
                1e-6,
            );
            compare(
                &format!("L{il} expert weights"),
                &weights,
                &l("ffn_moe_weights_norm").data,
                1e-6,
            );
        }
    };

    for il in [0usize, 3] {
        let w = MoeWeights::from_model(&m, il, &d).unwrap();
        check_router("p1", il, &w, true);
        let l = |name: &str| load(&format!("{name}-{il}#0"));
        let x = load(&format!("hc_mixed-{il}#1"));
        let n_tok = x.ne[1];
        let (ga, gw) = (l("ffn_moe_argsort"), l("ffn_moe_weights_norm"));
        let (g_gate, g_up, g_sw, g_down) = (
            l("ffn_moe_gate"),
            l("ffn_moe_up"),
            l("ffn_moe_swiglu"),
            l("ffn_moe_down"),
        );
        let n_ff = w.up[0].rows;
        let (mut gate, mut up) = (vec![0.0; n_ff * k * n_tok], vec![0.0; n_ff * k * n_tok]);
        let (mut sw, mut down) = (vec![0.0; n_ff * k * n_tok], vec![0.0; n * k * n_tok]);
        let (mut weighted, mut out) = (vec![0.0; n * k * n_tok], vec![0.0; n * n_tok]);
        for t in 0..n_tok {
            let xq = q8_k_roundtrip(row(&x, n_tok, t));
            for s in 0..k {
                let e = row(&ga, n_tok, t)[s] as usize;
                let i = t * k + s;
                let f = i * n_ff..(i + 1) * n_ff;
                w.gate[e].matvec(&xq, &mut gate[f.clone()]).unwrap();
                w.up[e].matvec(&xq, &mut up[f.clone()]).unwrap();
                for j in f.clone() {
                    sw[j] = silu(g_gate.data[j]) * g_up.data[j];
                }
                let hq = q8_k_roundtrip(&g_sw.data[f]);
                w.down[e]
                    .matvec(&hq, &mut down[i * n..(i + 1) * n])
                    .unwrap();
                let wt = row(&gw, n_tok, t)[s];
                for j in 0..n {
                    let v = g_down.data[i * n + j] * wt;
                    weighted[i * n + j] = v;
                    out[t * n + j] = if s == 0 { v } else { out[t * n + j] + v };
                }
            }
        }
        compare(&format!("L{il} expert gate"), &gate, &g_gate.data, 1e-5);
        compare(&format!("L{il} expert up"), &up, &g_up.data, 1e-5);
        compare(&format!("L{il} expert swiglu"), &sw, &g_sw.data, 1e-6);
        compare(&format!("L{il} expert down"), &down, &g_down.data, 1e-5);
        compare(
            &format!("L{il} weighted"),
            &weighted,
            &l("ffn_moe_weighted").data,
            1e-6,
        );
        compare(
            &format!("L{il} routed sum"),
            &out,
            &l("ffn_moe_out").data,
            1e-6,
        );

        // Whole FFN (routed + shared), no rounding emulation.
        let mut y = vec![0.0; n * n_tok];
        for t in 0..n_tok {
            forward(&d, &w, row(&x, n_tok, t), &mut y[t * n..(t + 1) * n]).unwrap();
        }
        compare(
            &format!("L{il} MoE FFN end to end"),
            &y,
            &l("ffn_out").data,
            5e-2,
        );
    }

    let w = MoeWeights::from_model(&m, 3, &d).unwrap();
    check_router("p2", 3, &w, false);
}

/// MTP block (blk.40) on p1, driven as llama.cpp's speculative driver does: token k with the
/// main model's h of position k − 1. Stages from llama.cpp's own inputs, then the whole step.
#[test]
#[ignore]
fn mtp_matches_llama_cpp() {
    use rustico_cpu::reference::{hc, moe, mtp::*, qsa};
    let m = model();
    let (attn, cfg) = qsa_setup(&m);
    let d = MtpDims {
        hc: hc::HcDims {
            n_embd: cfg.n_embd as usize,
            count: cfg.hyper_conn.count as usize,
            low_rank: cfg.hyper_conn.low_rank as usize,
            eps: cfg.rms_eps,
        },
        attn,
        moe: moe::MoeDims {
            n_expert: cfg.moe.n_expert as usize,
            n_used: cfg.moe.n_expert_used as usize,
        },
    };
    let il = cfg.n_layer() as usize;
    let w = MtpWeights::from_model(&m, il, &d).unwrap();
    let (n, wd) = (d.hc.n_embd, d.hc.width());
    let l = |name: &str| load(&format!("mtp/{name}"));
    let toks = load_tokens("p1");
    let n_tok = toks.len();

    // The main model's h is its last residual.
    let h = load("h_nextn#0");
    compare(
        "h_nextn = l_last of the last layer",
        &h.data,
        &load(&format!("l_last-{}#0", il - 1)).data,
        0.0,
    );
    let h_in = |t: usize| -> Vec<f32> {
        if t == 0 {
            vec![0.0; wd]
        } else {
            row(&h, n_tok, t - 1).to_vec()
        }
    };

    // Input projection, staged.
    let (mut e, mut en, mut hn, mut eh) =
        (vec![0.0; n * n_tok], Vec::new(), Vec::new(), Vec::new());
    for (t, &tok) in toks.iter().enumerate() {
        let et = &mut e[t * n..(t + 1) * n];
        w.tok_embd.row(tok as usize, et).unwrap();
        let mut a = vec![0.0; n];
        rustico_cpu::reference::rms_norm(et, Some(&w.enorm), d.hc.eps, &mut a);
        let mut b = vec![0.0; wd];
        rustico_cpu::reference::rms_norm(&h_in(t), Some(&w.hnorm), d.hc.eps, &mut b);
        for s in 0..d.hc.count {
            en.extend_from_slice(&a);
            hn.extend_from_slice(&b[s * n..(s + 1) * n]);
            let cat: Vec<f32> = a.iter().chain(&b[s * n..(s + 1) * n]).copied().collect();
            let mut o = vec![0.0; n];
            w.eh_proj.matvec(&q8_k_roundtrip(&cat), &mut o).unwrap();
            eh.extend(o);
        }
    }
    compare("token embedding", &e, &l("mtp_tok_embd-40#0").data, 0.0);
    compare("enorm", &en, &l("mtp_enorm-40#0").data, 1e-6);
    compare(
        "hnorm (whole residual)",
        &hn,
        &l("mtp_hnorm-40#0").data,
        1e-6,
    );
    compare(
        "eh_proj per stream (Q4_K)",
        &eh,
        &l("mtp_eh_proj-40#0").data,
        1e-5,
    );

    // Sub-blocks from llama.cpp's inputs, no rounding emulation.
    let mix_from = |w_mix: &hc::HcMixWeights, src: &Act| -> Vec<f32> {
        let mut y = vec![0.0; n * n_tok];
        for t in 0..n_tok {
            hc::mix(&d.hc, w_mix, row(src, n_tok, t), &mut y[t * n..(t + 1) * n]).unwrap();
        }
        y
    };
    let eh_g = l("mtp_eh_proj-40#0");
    compare(
        "attention mix",
        &mix_from(&w.attn_mix, &eh_g),
        &l("hc_mixed-40#0").data,
        5e-2,
    );
    let xa = l("hc_mixed-40#0");
    let mut cache = qsa::QsaCache::default();
    let mut y = vec![0.0; n * n_tok];
    for t in 0..n_tok {
        qsa::forward_token(
            &d.attn,
            &w.attn,
            row(&xa, n_tok, t),
            &mut cache,
            &mut y[t * n..(t + 1) * n],
        )
        .unwrap();
    }
    compare(
        "sparse attention (own cache)",
        &y,
        &l("attn_output-40#0").data,
        5e-2,
    );
    // The same attention, staged with ggml's rounding: blk.40's q, k, v, o are all Q4_K.
    let proj = |mat: &rustico_cpu::reference::Matrix| -> Vec<f32> {
        let mut o = vec![0.0; mat.rows * n_tok];
        for t in 0..n_tok {
            mat.matvec(
                &q8_k_roundtrip(row(&xa, n_tok, t)),
                &mut o[t * mat.rows..(t + 1) * mat.rows],
            )
            .unwrap();
        }
        o
    };
    compare(
        "MTP q|gate proj. (Q4_K)",
        &proj(&w.attn.q),
        &l("Qcur_full-40#0").data,
        1e-5,
    );
    compare(
        "MTP k proj. (Q4_K)",
        &proj(&w.attn.k),
        &l("Kcur-40#0").data,
        1e-5,
    );
    compare(
        "MTP v proj. (Q4_K)",
        &proj(&w.attn.v),
        &l("Vcur-40#0").data,
        1e-5,
    );
    let qa = l("Qcur-40#0");
    let kv = qsa::QsaCache {
        k: l("Kcur-40#1").data,
        v: l("Vcur-40#0").data,
        len: n_tok,
        ..Default::default()
    };
    let qd = d.attn.q_dim();
    let mut o = vec![0.0; qd * n_tok];
    for t in 0..n_tok {
        let cells = qsa::select_positions(&d.attn, t, &vec![0.0; (t + 1) / d.attn.kpool]);
        qsa::attend(
            &d.attn,
            row(&qa, n_tok, t),
            &kv,
            &cells,
            &mut o[t * qd..(t + 1) * qd],
        );
    }
    let pre = l("attn_pregate-40#0");
    compare("MTP attention", &o, &pre.data, 1e-5);
    let qf = l("Qcur_full-40#0");
    let hdim = d.attn.head_dim;
    for t in 0..n_tok {
        let g = row(&qf, n_tok, t);
        let gated: Vec<f32> = row(&pre, n_tok, t)
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                v * rustico_cpu::reference::sigmoid(g[(i / hdim) * 2 * hdim + hdim + i % hdim])
            })
            .collect();
        w.attn
            .o
            .matvec(&q8_k_roundtrip(&gated), &mut y[t * n..(t + 1) * n])
            .unwrap();
    }
    compare(
        "MTP gate + out proj. (Q4_K)",
        &y,
        &l("attn_output-40#0").data,
        1e-5,
    );
    compare(
        "FFN mix",
        &mix_from(&w.ffn_mix, &l("hc_combine-40#0")),
        &l("hc_mixed-40#1").data,
        5e-2,
    );
    let xf = l("hc_mixed-40#1");
    let ga = l("ffn_moe_argsort-40#0");
    for t in 0..n_tok {
        let mut lg = vec![0.0; d.moe.n_expert];
        w.ffn.router.matvec(row(&xf, n_tok, t), &mut lg).unwrap();
        let (e, _) = moe::route(&d.moe, &moe::softmax(&lg));
        let theirs: Vec<usize> = row(&ga, n_tok, t)[..d.moe.n_used]
            .iter()
            .map(|&v| v as usize)
            .collect();
        assert_eq!(e, theirs, "MTP top-8, t={t}");
        moe::forward(
            &d.moe,
            &w.ffn,
            row(&xf, n_tok, t),
            &mut y[t * n..(t + 1) * n],
        )
        .unwrap();
    }
    compare("MoE FFN", &y, &l("ffn_out-40#0").data, 5e-2);
    compare(
        "final mixer",
        &mix_from(&w.head_mix, &l("h_nextn-40#0")),
        &l("result_norm#0").data,
        5e-2,
    );

    // Logits from llama.cpp's normalized output, Q8_K activations emulated (Q6_K output).
    let rn = l("result_norm#0");
    let gl = l("logits#0");
    let n_vocab = gl.ne[0];
    let mut logit = vec![0.0f32; n_vocab * n_tok];
    std::thread::scope(|sc| {
        for (t, out) in logit.chunks_mut(n_vocab).enumerate() {
            let (w, rn) = (&w, &rn);
            sc.spawn(move || logits(w, &q8_k_roundtrip(row(rn, n_tok, t)), out).unwrap());
        }
    });
    compare("MTP logits (Q6_K)", &logit, &gl.data, 1e-5);
    let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let mut hits = 0;
    for t in 0..n_tok {
        let (a, b) = (
            argmax(row(
                &Act {
                    ne: gl.ne,
                    data: logit.clone(),
                },
                n_tok,
                t,
            )),
            argmax(row(&gl, n_tok, t)),
        );
        assert_eq!(a, b, "MTP top-1, t={t}");
        if t + 1 < n_tok && a as u32 == toks[t + 1] {
            hits += 1;
        }
    }
    // Draft acceptance in greedy: the MTP's top-1 at position t against the main model's.
    let main = load("logits#0");
    let agree = (0..n_tok)
        .filter(|&t| argmax(row(&gl, n_tok, t)) == argmax(row(&main, n_tok, t)))
        .count();
    eprintln!(
        "MTP top-1 = next prompt token on {hits}/{}; = main model top-1 on {agree}/{n_tok}",
        n_tok - 1
    );

    // The whole step, token by token with the block's own cache.
    let mut st = MtpState::default();
    let (mut h_out, mut norm) = (vec![0.0; wd * n_tok], vec![0.0; n * n_tok]);
    for (t, &tok) in toks.iter().enumerate() {
        forward_token(
            &d,
            &w,
            tok,
            &h_in(t),
            &mut st,
            &mut h_out[t * wd..(t + 1) * wd],
            &mut norm[t * n..(t + 1) * n],
        )
        .unwrap();
    }
    compare(
        "MTP step end to end: h",
        &h_out,
        &l("h_nextn-40#0").data,
        5e-2,
    );
    compare("MTP step end to end: norm", &norm, &rn.data, 5e-2);
}

/// Cosine similarity and max relative difference, without asserting.
fn similarity(got: &[f32], want: &[f32]) -> (f64, f64) {
    let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs() as f64));
    let diff = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
    let dot: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
    let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    (dot / (na * nb), diff / scale)
}

/// KL(p_want ‖ p_got) of the softmax of two logit rows, in nats.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lw, lg) = (lse(want), lse(got));
    want.iter()
        .zip(got)
        .map(|(&w, &g)| {
            let pw = (w as f64 - lw).exp();
            pw * ((w as f64 - lw) - (g as f64 - lg))
        })
        .sum()
}

/// The whole model on p1: every layer from llama.cpp's previous residual, then end to end
/// from the tokens to the logits.
#[test]
#[ignore]
fn model_matches_llama_cpp() {
    use rustico_cpu::reference::model::*;
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let mdl = Model::from_model(&m, &cfg).unwrap();
    let d = &mdl.dims;
    let toks = load_tokens("p1");
    let n_tok = toks.len();
    let wd = d.hc.width();
    let n_layer = d.layers.len();
    let input = |il: usize| {
        load(&if il == 0 {
            "hc_init#0".to_string()
        } else {
            format!("l_last-{}#0", il - 1)
        })
    };

    // 1. Each layer alone, from llama.cpp's input residual (layers in parallel), in exact f32
    //    and with ggml's activation rounding emulated.
    let per_layer = |emulate: bool| -> Vec<(f64, f64)> {
        std::thread::scope(|sc| {
            let handles: Vec<_> = (0..n_layer)
                .map(|il| {
                    let (mdl, toks) = (&mdl, &toks);
                    sc.spawn(move || {
                        rustico_cpu::reference::ggml_round::set_enabled(emulate);
                        let x = input(il);
                        let mut st = mdl.new_state();
                        let mut out = x.data.clone();
                        for (t, &tok) in toks.iter().enumerate() {
                            let es = st.engram.as_mut();
                            mdl.layer_step(
                                il,
                                &mut st.layers[il],
                                es,
                                tok,
                                &mut out[t * wd..(t + 1) * wd],
                            )
                            .unwrap();
                        }
                        similarity(&out, &load(&format!("l_last-{il}#0")).data)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let t0 = std::time::Instant::now();
    let (exact, emul) = (per_layer(false), per_layer(true));
    for il in 0..n_layer {
        let kind = format!("{:?}", d.layers[il]);
        let kind = kind.split_whitespace().next().unwrap();
        let ((c0, r0), (c1, r1)) = (exact[il], emul[il]);
        eprintln!(
            "layer {il:2} {kind:15} exact: rel {r0:.2e} cos {c0:.9} | ggml-rounded: rel {r1:.2e} cos {c1:.12}"
        );
    }
    eprintln!("per-layer passes: {:.1} s", t0.elapsed().as_secs_f64());
    // Each layer is right: exact f32 differs from ggml only by its activation rounding, and
    // with that emulated most layers agree to float noise; the others differ by one rounding
    // step flipped by summation order, which then propagates inside the layer.
    for il in 0..n_layer {
        assert!(
            exact[il].0 > 0.9995,
            "layer {il} exact: cosine {}",
            exact[il].0
        );
        assert!(
            emul[il].0 > 0.99999,
            "layer {il} ggml-rounded: cosine {}",
            emul[il].0
        );
    }
    let tight = emul.iter().filter(|(_, r)| *r < 1e-6).count();
    eprintln!("{tight}/{n_layer} layers within 1e-6 of llama.cpp with ggml rounding");
    // Observed on p1: 16/40 within 1e-6, 26/40 within 1e-4, worst 2.0e-3 (layer 19).
    assert!(tight * 4 >= n_layer, "only {tight} layers within 1e-6");

    // 2. End to end from the tokens.
    let t0 = std::time::Instant::now();
    let mut st = mdl.new_state();
    let mut res = vec![vec![0.0f32; wd * n_tok]; n_layer];
    let (mut h, mut norm) = (vec![0.0; wd], vec![0.0; d.n_embd * n_tok]);
    for (t, &tok) in toks.iter().enumerate() {
        mdl.forward_token(
            &mut st,
            tok,
            &mut h,
            &mut norm[t * d.n_embd..(t + 1) * d.n_embd],
            |il, r| res[il][t * wd..(t + 1) * wd].copy_from_slice(r),
        )
        .unwrap();
    }
    eprintln!(
        "end to end, {n_tok} tokens: {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    for il in (0..n_layer).step_by(4).chain([n_layer - 1]) {
        let (cos, rel) = similarity(&res[il], &load(&format!("l_last-{il}#0")).data);
        eprintln!(
            "end to end, residual after layer {il:2}: max rel diff {rel:.2e}  cosine {cos:.9}"
        );
    }
    compare("final norm", &norm, &load("result_norm#0").data, 1.0);

    let gl = load("logits#0");
    let nv = d.n_vocab;
    let mut logits = vec![0.0f32; nv * n_tok];
    std::thread::scope(|sc| {
        for (t, out) in logits.chunks_mut(nv).enumerate() {
            let (mdl, norm) = (&mdl, &norm);
            sc.spawn(move || {
                mdl.logits(&norm[t * d.n_embd..(t + 1) * d.n_embd], out)
                    .unwrap()
            });
        }
    });
    let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();

    // 3. End to end again, rounding matmul activations as ggml does: what is left is float
    //    summation order, so the logits must agree much more closely.
    rustico_cpu::reference::ggml_round::set_enabled(true);
    let mut st = mdl.new_state();
    let mut norm_e = vec![0.0; d.n_embd * n_tok];
    for (t, &tok) in toks.iter().enumerate() {
        mdl.forward_token(
            &mut st,
            tok,
            &mut h,
            &mut norm_e[t * d.n_embd..(t + 1) * d.n_embd],
            |_, _| {},
        )
        .unwrap();
    }
    rustico_cpu::reference::ggml_round::set_enabled(false);
    let mut logits_e = vec![0.0f32; nv * n_tok];
    std::thread::scope(|sc| {
        for (t, out) in logits_e.chunks_mut(nv).enumerate() {
            let (mdl, norm) = (&mdl, &norm_e);
            sc.spawn(move || {
                rustico_cpu::reference::ggml_round::set_enabled(true);
                mdl.logits(&norm[t * d.n_embd..(t + 1) * d.n_embd], out)
                    .unwrap()
            });
        }
    });
    let (mut same_e, mut kl_e_max, mut kl_e_sum) = (0, 0f64, 0f64);
    for t in 0..n_tok {
        let (a, b) = (
            &logits_e[t * nv..(t + 1) * nv],
            &gl.data[t * nv..(t + 1) * nv],
        );
        let k = kl(b, a);
        kl_e_max = kl_e_max.max(k);
        kl_e_sum += k;
        same_e += (argmax(a) == argmax(b)) as usize;
    }
    let (cos_e, rel_e) = similarity(&logits_e, &gl.data);
    eprintln!(
        "ggml rounding emulated: logits max rel diff {rel_e:.2e}  cosine {cos_e:.9}; top-1 {same_e}/{n_tok}; KL mean {:.2e} max {kl_e_max:.2e}",
        kl_e_sum / n_tok as f64
    );

    let mut same = 0;
    let mut kl_max = 0f64;
    let mut kl_sum = 0f64;
    for t in 0..n_tok {
        let (a, b) = (
            &logits[t * nv..(t + 1) * nv],
            &gl.data[t * nv..(t + 1) * nv],
        );
        let k = kl(b, a);
        kl_max = kl_max.max(k);
        kl_sum += k;
        let (ta, tb) = (argmax(a), argmax(b));
        same += (ta == tb) as usize;
        eprintln!("token {t:2}: top-1 {ta:6} vs llama.cpp {tb:6}  KL {k:.2e}");
    }
    let (cos, rel) = similarity(&logits, &gl.data);
    eprintln!(
        "exact f32: logits max rel diff {rel:.2e}  cosine {cos:.9}; top-1 {same}/{n_tok}; KL mean {:.2e} max {kl_max:.2e}",
        kl_sum / n_tok as f64
    );
    // APP.md §10: top-1 identical on 99%+ of the tokens. The KL threshold is calibrated on a
    // larger corpus (golden harness / perplexity items): on 12 tokens it is only a sanity bound.
    assert_eq!(same, n_tok, "top-1");
    assert!(kl_sum / (n_tok as f64) < 5e-2, "mean KL");
}

/// Greedy generation from p1: the 16 tokens llama.cpp generates
/// (`llama-simple -n 16 -ngl 0`, same text; ids from `rustico run --temp 0 --ids`).
#[test]
#[ignore]
fn greedy_generation_matches_llama_cpp() {
    use rustico_cpu::reference::model::*;
    const WANT: [u32; 16] = [
        33075, 888, 279, 15217, 5388, 13, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13,
    ];
    rustico_cpu::reference::set_threads(std::thread::available_parallelism().unwrap().get());
    let m = model();
    let cfg = ModelConfig::from_header(m.header()).unwrap();
    let mdl = Model::from_model(&m, &cfg).unwrap();
    let d = &mdl.dims;
    let mut st = mdl.new_state();
    let (mut h, mut norm) = (vec![0.0; d.hc.width()], vec![0.0; d.n_embd]);
    let mut logits = vec![0.0f32; d.n_vocab];
    for &t in &load_tokens("p1") {
        mdl.forward_token(&mut st, t, &mut h, &mut norm, |_, _| {})
            .unwrap();
    }
    let mut got = Vec::new();
    for _ in 0..WANT.len() {
        mdl.logits(&norm, &mut logits).unwrap();
        let next = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
            .unwrap() as u32;
        got.push(next);
        mdl.forward_token(&mut st, next, &mut h, &mut norm, |_, _| {})
            .unwrap();
    }
    rustico_cpu::reference::set_threads(1);
    assert_eq!(got, WANT);
}

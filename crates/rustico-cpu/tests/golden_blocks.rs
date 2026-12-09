//! Reference blocks vs llama.cpp activations of the real model (CPU run).
//! Prepare with `tools/act-dump/dump-m2.sh`, then
//! `RUSTICO_MODELS=… cargo test --release -p rustico-cpu --features golden -- --ignored --nocapture`.
#![cfg(feature = "golden")]

use std::path::{Path, PathBuf};

use rustico_cpu::reference::{Matrix, Rope, rms_norm_groups, sigmoid, silu, swiglu_ffn};
use rustico_gguf::GgufModel;
use rustico_model::ModelConfig;

struct Act {
    ne: [usize; 4],
    data: Vec<f32>,
}

fn act_dir() -> PathBuf {
    std::env::var("RUSTICO_ACT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/rustico/act")
        })
        .join("p1")
}

fn load(name: &str) -> Act {
    let p = act_dir().join(format!("{name}.bin"));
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

/// f32 → f16 → f32 with round-to-nearest-even (normal range only, enough for block scales).
fn round_f16(x: f32) -> f32 {
    let b = x.to_bits();
    let keep = b & !0x1fff;
    let rem = b & 0x1fff;
    let up = rem > 0x1000 || (rem == 0x1000 && (b & 0x2000) != 0);
    f32::from_bits(if up { keep + 0x2000 } else { keep })
}

/// What ggml feeds a Q8_0 dot product: `x` quantized to Q8_0 blocks of 32
/// (`quantize_row_q8_0_ref`) and dequantized back.
fn q8_0_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = round_f16(d);
        out.extend(b.iter().map(|&v| (v * id).round() * dh));
    }
    out
}

/// What ggml feeds a K-quant dot product: `x` quantized to Q8_K blocks of 256
/// (`quantize_row_q8_K_ref`: f32 scale, `-127/max` with the sign of the largest value).
fn q8_k_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(256) {
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in b {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let iscale = -127.0 / max;
        let d = 1.0 / iscale;
        // nearest_int in ggml rounds half to even (magic-number trick).
        out.extend(
            b.iter()
                .map(|&v| ((iscale * v).round_ties_even().min(127.0)) * d),
        );
    }
    out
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

//! `FastCpuBackend` against the f32 reference, op by op, on small random layers.
//!
//! With f32 weights the two compute the same thing and differ by the rounding of the sums. With
//! quantized weights the fast one also rounds the activations, as ggml does: the reference then
//! runs with `ggml_round`, which rounds them the same way. Batches of several sizes, with the
//! states carried from one to the next.

use rustico_backend::blocks::{
    DeltaNetDims, DeltaNetViews, EngramParams, EngramViews, HcDims, HcMixViews, MoeDims, MoeViews,
    QsaDims, QsaViews, Rope, SharedExpertViews,
};
use rustico_backend::{Backend, QTensor};
use rustico_cpu::reference::ggml_round;
use rustico_cpu::{CpuBackend, FastCpuBackend};
use rustico_gguf::GgmlType as G;

struct Rng(u64);

impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (((self.0 >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// `cols × rows × n` weights of type `ty`, as stored.
    fn weights(&mut self, ty: G, shape: [usize; 3], scale: f32) -> Stored {
        let x = self.vec(shape.iter().product(), scale);
        let data = match ty {
            G::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
            G::BF16 => x
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            _ => rustico_quant::encode::quantize(ty, &x).unwrap(),
        };
        Stored { ty, shape, data }
    }
}

struct Stored {
    ty: G,
    shape: [usize; 3],
    data: Vec<u8>,
}

impl Stored {
    fn view(&self) -> QTensor<'_> {
        QTensor::new("t", self.ty, self.shape, &self.data).unwrap()
    }
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        worst <= tol * size,
        "{what}: {:e} of the largest",
        worst / size
    );
}

/// The weight types of a case and the batches it is fed.
const TYPES: [G; 5] = [G::F32, G::Q8_0, G::Q4_0, G::Q4_K, G::Q5_K];
const BATCHES: [usize; 5] = [1, 7, 40, 1, 3];
const TOL: f32 = 2e-5;

fn backends() -> (FastCpuBackend, CpuBackend) {
    (FastCpuBackend::new(Some(3)), CpuBackend::new())
}

/// Runs `f` with the reference rounding the activations as `ty` needs.
fn rounding(ty: G, f: impl FnOnce()) {
    ggml_round::set_enabled(ty != G::F32);
    f();
    ggml_round::set_enabled(false);
}

#[test]
fn products_of_every_type() {
    let (fast, slow) = backends();
    let mut r = Rng(1);
    let all = [G::F32, G::BF16, G::Q8_0, G::Q4_0, G::Q4_K, G::Q5_K, G::Q6_K];
    for ty in all {
        // small ones stay on one thread
        for rows in [3, 100] {
            let w = r.weights(ty, [512, rows, 1], 1.0);
            let (a, b) = (
                fast.prepare_matrix(&w.view()).unwrap(),
                slow.prepare_matrix(&w.view()).unwrap(),
            );
            for n in [1, 2, 33, 70] {
                let x = r.vec(n * 512, 2.0);
                let (mut ya, mut yb) = (vec![0.0; n * rows], vec![0.0; n * rows]);
                fast.matmul(&a, &x, &mut ya, n).unwrap();
                rounding(if ty == G::BF16 { G::F32 } else { ty }, || {
                    slow.matmul(&b, &x, &mut yb, n).unwrap()
                });
                close(&format!("{ty:?} × {n}"), &ya, &yb, TOL);
            }
        }
    }
}

#[test]
fn f32_weights_that_are_bf16_give_the_same_product() {
    let (fast, _) = backends();
    let mut r = Rng(9);
    let half = r.weights(G::BF16, [512, 100, 1], 1.0);
    let full = Stored {
        ty: G::F32,
        shape: half.shape,
        data: half
            .data
            .chunks(2)
            .flat_map(|v| [0, 0, v[0], v[1]])
            .collect(),
    };
    let x = r.vec(512, 2.0);
    let (mut a, mut b) = (vec![0.0; 100], vec![0.0; 100]);
    fast.matmul(&fast.prepare_matrix(&half.view()).unwrap(), &x, &mut a, 1)
        .unwrap();
    fast.matmul(&fast.prepare_matrix(&full.view()).unwrap(), &x, &mut b, 1)
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn hyper_connections() {
    let (fast, slow) = backends();
    let mut r = Rng(2);
    let d = HcDims {
        n_embd: 256,
        count: 4,
        low_rank: 256,
        eps: 1e-6,
    };
    for ty in TYPES {
        let norm = r.weights(G::F32, [d.width(), 1, 1], 1.0);
        let down = r.weights(ty, [d.width(), d.low_rank + d.count, 1], 0.3);
        let up = r.weights(ty, [d.low_rank, d.width(), 1], 0.3);
        let v = HcMixViews {
            norm: norm.view(),
            down: down.view(),
            up: up.view(),
        };
        let (a, b) = (
            fast.prepare_hc_mix(&d, &v).unwrap(),
            slow.prepare_hc_mix(&d, &v).unwrap(),
        );
        for n in BATCHES {
            let res = r.vec(n * d.width(), 3.0);
            let run = |fast_side: bool| {
                let (mut y, mut inj) = (vec![0.0; n * d.n_embd], vec![0.0; n * d.count]);
                let mut res = res.clone();
                if fast_side {
                    fast.hc_mix(&d, &a, &res, &mut y, Some(&mut inj), n)
                        .unwrap();
                    fast.hc_combine(&d, &mut res, &y, &inj, n).unwrap();
                } else {
                    slow.hc_mix(&d, &b, &res, &mut y, Some(&mut inj), n)
                        .unwrap();
                    slow.hc_combine(&d, &mut res, &y, &inj, n).unwrap();
                }
                (y, inj, res)
            };
            let got = run(true);
            rounding(ty, || {
                let want = run(false);
                // rounded, a last-bit difference can move an activation by a whole step
                let tol = if ty == G::F32 { TOL } else { 5e-3 };
                close(&format!("mix {ty:?}"), &got.0, &want.0, tol);
                close(&format!("inject {ty:?}"), &got.1, &want.1, TOL);
                close(&format!("residual {ty:?}"), &got.2, &want.2, tol);
            });
        }
    }
}

#[test]
fn delta_net() {
    let (fast, slow) = backends();
    let mut r = Rng(3);
    let d = DeltaNetDims {
        n_k_heads: 2,
        n_v_heads: 4,
        head_dim: 128,
        conv_kernel: 4,
        eps: 1e-6,
    };
    let (ne, ch) = (256, d.conv_channels());
    for ty in TYPES {
        let w = [
            r.weights(ty, [ne, ch + d.v_dim(), 1], 0.2),
            r.weights(G::F32, [ne, 2 * d.n_v_heads, 1], 0.2),
            r.weights(G::F32, [d.conv_kernel, ch, 1], 1.0),
            r.weights(G::F32, [d.n_v_heads, 1, 1], 1.0),
            r.weights(G::F32, [d.n_v_heads, 1, 1], 0.1),
            r.weights(G::F32, [d.head_dim, 1, 1], 1.0),
            r.weights(ty, [d.v_dim(), ne, 1], 0.2),
        ];
        let v = DeltaNetViews {
            qkvz: w[0].view(),
            beta_alpha: w[1].view(),
            conv1d: w[2].view(),
            dt_bias: w[3].view(),
            a: w[4].view(),
            norm: w[5].view(),
            out: w[6].view(),
        };
        let (a, b) = (
            fast.prepare_delta_net(&d, &v).unwrap(),
            slow.prepare_delta_net(&d, &v).unwrap(),
        );
        let (mut sa, mut sb) = (
            fast.new_delta_net_state(&d).unwrap(),
            slow.new_delta_net_state(&d).unwrap(),
        );
        for n in BATCHES {
            let x = r.vec(n * ne, 1.0);
            let (mut ya, mut yb) = (vec![0.0; n * ne], vec![0.0; n * ne]);
            fast.delta_net(&d, &a, &x, &mut sa, &mut ya, n).unwrap();
            rounding(ty, || {
                slow.delta_net(&d, &b, &x, &mut sb, &mut yb, n).unwrap()
            });
            // rounded, a last-bit difference can move an activation by a whole step
            let tol = if ty == G::F32 { TOL } else { 5e-3 };
            close(&format!("delta net {ty:?}"), &ya, &yb, tol);
            close(&format!("memory {ty:?}"), &sa.ssm, &sb.ssm, TOL);
            close(&format!("convolution {ty:?}"), &sa.conv, &sb.conv, TOL);
        }
        // back to token `j` of a pass of 5: the bits of a pass of `j + 1`
        let x = r.vec(5 * ne, 1.0);
        for j in 0..5 {
            let mut short = fast.new_delta_net_state(&d).unwrap();
            fast.copy_delta_net(&mut short, &sa).unwrap();
            let mut full = fast.new_delta_net_state(&d).unwrap();
            fast.copy_delta_net(&mut full, &sa).unwrap();
            let mut y = vec![0.0; 5 * ne];
            fast.delta_net(&d, &a, &x, &mut short, &mut y, j + 1)
                .unwrap();
            assert!(!fast.delta_net_restore(&mut full, 0).unwrap());
            fast.delta_net_capture(&mut full, true).unwrap();
            fast.delta_net(&d, &a, &x, &mut full, &mut y, 5).unwrap();
            fast.delta_net_capture(&mut full, false).unwrap();
            assert!(!fast.delta_net_restore(&mut full, 5).unwrap());
            assert!(fast.delta_net_restore(&mut full, j).unwrap());
            assert_eq!(full.ssm, short.ssm, "token {j}");
            assert_eq!(full.conv, short.conv, "token {j}");
        }
    }
}

#[test]
fn sparse_attention() {
    let (fast, slow) = backends();
    let mut r = Rng(4);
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
        // fewer than the tokens of the test: blocks are left out
        top_k: 16,
    };
    let ne = 256;
    for ty in TYPES {
        let f = |r: &mut Rng, n| r.weights(G::F32, [n, 1, 1], 1.0);
        let w = [
            r.weights(ty, [ne, 2 * d.q_dim(), 1], 0.2),
            r.weights(ty, [ne, d.kv_dim(), 1], 0.2),
            r.weights(ty, [ne, d.kv_dim(), 1], 0.2),
            f(&mut r, d.head_dim),
            f(&mut r, d.head_dim),
            r.weights(ty, [d.q_dim(), ne, 1], 0.2),
            r.weights(ty, [ne, d.idx_n_head * d.idx_head_dim, 1], 0.2),
            r.weights(ty, [ne, d.idx_head_dim, 1], 0.2),
            f(&mut r, d.idx_head_dim),
            f(&mut r, d.idx_head_dim),
        ];
        let v = QsaViews {
            q: w[0].view(),
            k: w[1].view(),
            v: w[2].view(),
            q_norm: w[3].view(),
            k_norm: w[4].view(),
            o: w[5].view(),
            idx_q: w[6].view(),
            idx_k: w[7].view(),
            idx_q_norm: w[8].view(),
            idx_k_norm: w[9].view(),
        };
        let (a, b) = (
            fast.prepare_attention(&d, &v).unwrap(),
            slow.prepare_attention(&d, &v).unwrap(),
        );
        let (mut sa, mut sb) = (
            fast.new_attention_state(&d).unwrap(),
            slow.new_attention_state(&d).unwrap(),
        );
        for n in BATCHES {
            let x = r.vec(n * ne, 1.0);
            let (mut ya, mut yb) = (vec![0.0; n * ne], vec![0.0; n * ne]);
            fast.sparse_attention(&d, &a, &x, &mut sa, &mut ya, n)
                .unwrap();
            rounding(ty, || {
                slow.sparse_attention(&d, &b, &x, &mut sb, &mut yb, n)
                    .unwrap()
            });
            let tol = if ty == G::F32 { TOL } else { 5e-3 };
            close(&format!("attention {ty:?}"), &ya, &yb, tol);
            assert_eq!(sa.len, sb.len);
            close("keys", &sa.k, &sb.k, TOL);
            close("values", &sa.v, &sb.v, TOL);
            close("pooled keys", &sa.pooled, &sb.pooled, TOL);
        }
        for len in [51, 50, 48, 47, 3] {
            assert!(fast.truncate_attention(&d, &mut sa, len).unwrap());
            assert_eq!(sa.len, len);
            assert_eq!(sa.k.len(), len * d.kv_dim());
            assert_eq!(sa.v.len(), len * d.kv_dim());
            assert_eq!(sa.idx_k_raw.len(), len * d.idx_head_dim);
            assert_eq!(sa.pooled.len(), len / d.kpool * d.idx_head_dim);
        }
        assert!(!fast.truncate_attention(&d, &mut sa, 4).unwrap());
    }
}

#[test]
fn mixture_of_experts() {
    let (fast, slow) = backends();
    let mut r = Rng(5);
    let d = MoeDims {
        n_expert: 6,
        n_used: 3,
    };
    let (ne, ff) = (512, 256);
    for ty in TYPES {
        let w = [
            r.weights(G::F32, [ne, d.n_expert, 1], 0.2),
            r.weights(ty, [ne, ff, d.n_expert], 0.2),
            r.weights(ty, [ne, ff, d.n_expert], 0.2),
            r.weights(ty, [ff, ne, d.n_expert], 0.2),
            r.weights(ty, [ne, ff, 1], 0.2),
            r.weights(ty, [ne, ff, 1], 0.2),
            r.weights(ty, [ff, ne, 1], 0.2),
            r.weights(G::F32, [ne, 1, 1], 0.2),
        ];
        let v = MoeViews {
            router: w[0].view(),
            up: w[1].view(),
            gate: w[2].view(),
            down: w[3].view(),
            shared: Some(SharedExpertViews {
                up: w[4].view(),
                gate: w[5].view(),
                down: w[6].view(),
                gate_inp: w[7].view(),
            }),
        };
        let (a, b) = (
            fast.prepare_moe(&d, &v).unwrap(),
            slow.prepare_moe(&d, &v).unwrap(),
        );
        for n in BATCHES {
            let x = r.vec(n * ne, 1.0);
            let (mut ya, mut yb) = (vec![0.0; n * ne], vec![0.0; n * ne]);
            fast.moe_ffn(&d, &a, &x, &mut ya, n).unwrap();
            rounding(ty, || slow.moe_ffn(&d, &b, &x, &mut yb, n).unwrap());
            let tol = if ty == G::F32 { TOL } else { 5e-3 };
            close(&format!("experts {ty:?}"), &ya, &yb, tol);
        }
    }
}

#[test]
fn engram() {
    let (fast, slow) = backends();
    let mut r = Rng(6);
    let p = EngramParams {
        n_embd: 300,
        count: 2,
        eps: 1e-6,
        ngram_size: 3,
        conv_kernel: 4,
        head_dim: 32,
        eos: 9,
        multipliers: vec![23703573157769, 20109073645365, 8052911324071],
        vocab_sizes: vec![50, 53, 59, 61],
        heads_per_ngram: 2,
        offsets: vec![0, 50, 103, 162],
    };
    let cols = p.n_heads() * p.head_dim;
    let w = [
        r.weights(G::Q8_0, [p.head_dim, 223, 1], 1.0),
        r.weights(G::BF16, [cols, p.width(), 1], 0.2),
        r.weights(G::BF16, [cols, p.n_embd, 1], 0.2),
        r.weights(G::F32, [p.width(), 1, 1], 1.0),
        r.weights(G::F32, [p.width(), 1, 1], 1.0),
        r.weights(G::F32, [p.width(), 1, 1], 1.0),
        r.weights(G::F32, [p.conv_kernel, p.width(), 1], 1.0),
    ];
    let v = EngramViews {
        table: w[0].view(),
        key: w[1].view(),
        value: w[2].view(),
        norm_key: w[3].view(),
        norm_query: w[4].view(),
        norm_conv: w[5].view(),
        conv1d: w[6].view(),
    };
    let (a, b) = (
        fast.prepare_engram(&p, &v).unwrap(),
        slow.prepare_engram(&p, &v).unwrap(),
    );
    let (mut sa, mut sb) = (
        fast.new_engram_state(&p).unwrap(),
        slow.new_engram_state(&p).unwrap(),
    );
    let mut tok = 3u32;
    for n in BATCHES {
        // the end-of-sequence token among them cuts the n-grams
        let tokens: Vec<u32> = (0..n)
            .map(|_| {
                tok = (tok * 7 + 5) % 31;
                tok
            })
            .collect();
        let res = r.vec(n * p.width(), 1.0);
        let (mut ra, mut rb) = (res.clone(), res);
        fast.engram_prefetch(&p, &a, &tokens, &sa).unwrap();
        fast.engram(&p, &a, &tokens, &mut sa, &mut ra).unwrap();
        slow.engram(&p, &b, &tokens, &mut sb, &mut rb).unwrap();
        close("engram", &ra, &rb, TOL);
        close("history", &sa.conv, &sb.conv, TOL);
        assert_eq!(sa.prev, sb.prev);
    }
    let tokens = [4, 9, 17, 2, 30, 8, 1, 5, 7, 11, 3, 6];
    let start = fast.save_engram(&sa).unwrap();
    for j in 0..tokens.len() {
        let run = |n: usize, capture: bool| {
            let mut s = fast.new_engram_state(&p).unwrap();
            fast.load_engram(&mut s, &start).unwrap();
            fast.engram_capture(&mut s, capture).unwrap();
            let mut res = vec![1.0; n * p.width()];
            fast.engram(&p, &a, &tokens[..n], &mut s, &mut res).unwrap();
            s
        };
        let short = run(j + 1, false);
        let mut full = run(tokens.len(), true);
        assert!(fast.engram_restore(&mut full, j).unwrap());
        assert_eq!(full.conv, short.conv, "token {j}");
        assert_eq!(full.prev, short.prev, "token {j}");
    }
}

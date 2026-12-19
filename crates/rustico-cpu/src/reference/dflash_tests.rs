//! The DFlash 2 pass against an independent f64 implementation of the same semantics, on a
//! tiny random drafter written as a GGUF file.

use rustico_gguf::writer::GgufWriter;
use rustico_gguf::{GgmlType, GgufModel, Value, ValueType};
use rustico_spec::block::{BlockDrafter, DraftError, DraftTarget};

use super::{DFlash, OnBackend, top_k};

const H: usize = 16;
const HQ: usize = 4;
const HKV: usize = 2;
const D: usize = 8;
const I: usize = 24;
const L: usize = 2;
const B: usize = 4;
const WIN: usize = 5;
const V: usize = 40;
const TL: [usize; 2] = [1, 3];
const GRP: usize = 4;
const R: usize = 8;
const TOPK: usize = 5;
const MASK: u32 = 39;
const THETA: f64 = 1e4;
const EPS: f64 = 1e-6;
const F: usize = TL.len() * H;
const PN: usize = 2 * 2 * (H / GRP);

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

/// Every tensor of the toy drafter (row-major `[rows][cols]`), and the fake target's tables.
struct Toy {
    t: Vec<(String, Vec<usize>, Vec<f32>)>,
    embed: Vec<f32>,
    head: Vec<f32>,
}

impl Toy {
    fn new(seed: u64) -> Self {
        let mut g = Rng(seed);
        let mut t = Vec::new();
        let mut mat = |name: String, rows: usize, cols: usize, g: &mut Rng| {
            let s = 1.2 / (cols as f32).sqrt();
            t.push((name, vec![cols, rows], g.vec(rows * cols, s)));
        };
        mat("fc.weight".into(), H, F, &mut g);
        mat("selector.proj.weight".into(), R, H, &mut g);
        mat("selector.pred_codebook".into(), V, R, &mut g);
        mat("selector.succ_codebook".into(), V, R, &mut g);
        for l in 0..L {
            let n = |s: &str| format!("blk.{l}.{s}");
            mat(n("attn_q.weight"), HQ * D, H, &mut g);
            mat(n("attn_k.weight"), HKV * D, H, &mut g);
            mat(n("attn_v.weight"), HKV * D, H, &mut g);
            mat(n("attn_output.weight"), H, HQ * D, &mut g);
            mat(n("ffn_gate.weight"), I, H, &mut g);
            mat(n("ffn_up.weight"), I, H, &mut g);
            mat(n("ffn_down.weight"), H, I, &mut g);
            mat(n("attn_conv_proj.weight"), PN, H, &mut g);
            mat(n("ffn_conv_proj.weight"), PN, H, &mut g);
        }
        let mut norm = |name: String, n: usize, g: &mut Rng| {
            let v = g.vec(n, 0.3).into_iter().map(|x| 1.0 + x).collect();
            t.push((name, vec![n], v));
        };
        norm("hidden_norm.weight".into(), H, &mut g);
        norm("output_norm.weight".into(), H, &mut g);
        for l in 0..L {
            let n = |s: &str| format!("blk.{l}.{s}");
            norm(n("attn_norm.weight"), H, &mut g);
            norm(n("ffn_norm.weight"), H, &mut g);
            norm(n("attn_q_norm.weight"), D, &mut g);
            norm(n("attn_k_norm.weight"), D, &mut g);
        }
        for l in 0..L {
            for s in ["attn_conv_base", "ffn_conv_base"] {
                t.push((format!("blk.{l}.{s}"), vec![H, 2, 2], g.vec(4 * H, 0.7)));
            }
        }
        let embed = g.vec(V * H, 1.0);
        let head = g.vec(V * H, 1.0);
        Toy { t, embed, head }
    }

    fn get(&self, name: &str) -> Vec<f64> {
        let (_, _, v) = self.t.iter().find(|x| x.0 == name).expect(name);
        v.iter().map(|&x| x as f64).collect()
    }

    fn gguf(&self, causal: bool, conv_taps: u32) -> Vec<u8> {
        let mut w = GgufWriter::new();
        let a = |k: &str| format!("dflash2.{k}");
        let u = |x: usize| Value::U32(x as u32);
        w.add_kv("general.architecture", Value::String("dflash2".into()))
            .add_kv(a("block_count"), u(L))
            .add_kv(a("embedding_length"), u(H))
            .add_kv(a("feed_forward_length"), u(I))
            .add_kv(a("attention.head_count"), u(HQ))
            .add_kv(a("attention.head_count_kv"), u(HKV))
            .add_kv(a("attention.key_length"), u(D))
            .add_kv(a("attention.value_length"), u(D))
            .add_kv(
                a("attention.layer_norm_rms_epsilon"),
                Value::F32(EPS as f32),
            )
            .add_kv(a("attention.sliding_window"), u(WIN))
            .add_kv(a("attention.causal"), Value::Bool(causal))
            .add_kv(a("context_length"), Value::U64(4096))
            .add_kv(a("rope.freq_base"), Value::F32(THETA as f32))
            .add_kv(a("vocab_size"), u(V))
            .add_kv(a("block_size"), u(B))
            .add_kv(
                a("target_layers"),
                Value::Array(
                    ValueType::I32,
                    TL.iter().map(|&l| Value::I32(l as i32)).collect(),
                ),
            )
            .add_kv(a("mask_token_id"), Value::U32(MASK))
            .add_kv(a("conv_kernel_size"), Value::U32(conv_taps))
            .add_kv(a("conv_group_size"), u(GRP))
            .add_kv(a("selector_rank"), u(R))
            .add_kv(a("selector_top_k"), u(TOPK));
        for (name, dims, v) in &self.t {
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.add_tensor(name.clone(), &dims, GgmlType::F32, bytes)
                .unwrap();
        }
        w.to_bytes()
    }
}

/// A GGUF file in the temp folder, removed on drop.
struct TmpFile(std::path::PathBuf);
impl TmpFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let p = std::env::temp_dir().join(format!(
            "rustico-dflash-{tag}-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&p, bytes).unwrap();
        Self(p)
    }
}
impl Drop for TmpFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct FakeTarget<'t>(&'t Toy);
impl DraftTarget for FakeTarget<'_> {
    fn embed(&mut self, tokens: &[u32], out: &mut [f32]) -> Result<(), DraftError> {
        for (t, o) in tokens.iter().zip(out.chunks_mut(H)) {
            o.copy_from_slice(&self.0.embed[*t as usize * H..(*t as usize + 1) * H]);
        }
        Ok(())
    }
    fn head_top_k(
        &mut self,
        h: &[f32],
        k: usize,
        out: &mut [Vec<(u32, f32)>],
    ) -> Result<(), DraftError> {
        for (x, o) in h.chunks(H).zip(out.iter_mut()) {
            let logits: Vec<f32> = (0..V)
                .map(|v| (0..H).map(|c| self.0.head[v * H + c] * x[c]).sum())
                .collect();
            *o = top_k(&logits, k);
        }
        Ok(())
    }
}

// ---- the f64 reference ----------------------------------------------------------------------

fn mv(w: &[f64], rows: usize, x: &[f64]) -> Vec<f64> {
    let cols = x.len();
    assert_eq!(w.len(), rows * cols);
    (0..rows)
        .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
        .collect()
}

fn rms(x: &[f64], w: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + EPS).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}

fn heads_norm_rope(x: &[f64], w: &[f64], pos: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for h in x.chunks(D) {
        let n = rms(h, w);
        let mut r = vec![0.0; D];
        for i in 0..D / 2 {
            let a = pos as f64 * THETA.powf(-((2 * i) as f64) / D as f64);
            r[i] = n[i] * a.cos() - n[i + D / 2] * a.sin();
            r[i + D / 2] = n[i + D / 2] * a.cos() + n[i] * a.sin();
        }
        out.extend(r);
    }
    out
}

/// `conv_side` of the module docs over the rows of `x` (`B'` rows of `H`).
fn conv(x: &[Vec<f64>], dyn_: &[Vec<f64>], base: &[f64], side: usize) -> Vec<Vec<f64>> {
    let g = H / GRP;
    (0..x.len())
        .map(|t| {
            (0..H)
                .map(|c| {
                    let k0 = base[(side * 2) * H + c] + dyn_[t][(side * 2) * g + c / GRP];
                    let k1 = base[(side * 2 + 1) * H + c] + dyn_[t][(side * 2 + 1) * g + c / GRP];
                    let prev = if t > 0 { x[t - 1][c] } else { 0.0 };
                    k0 * x[t][c] + k1 * prev
                })
                .collect()
        })
        .collect()
}

struct RefOut {
    hidden: Vec<Vec<f64>>,
    /// Per draft row: `(token, score)` of the top-k (by the f32 order of the pass).
    drafts: Vec<u32>,
    scores: Vec<Vec<f64>>,
}

/// The block `ids` at `start` with context features `feats[p]` for positions `0 .. start`.
fn reference(toy: &Toy, feats: &[Vec<f64>], ids: &[u32], start: usize, causal: bool) -> RefOut {
    let b = ids.len();
    let ln = |l: usize, s: &str| toy.get(&format!("blk.{l}.{s}"));
    // context
    let fc = toy.get("fc.weight");
    let ctx_t: Vec<Vec<f64>> = feats
        .iter()
        .map(|f| rms(&mv(&fc, H, f), &toy.get("hidden_norm.weight")))
        .collect();
    let mut res: Vec<Vec<f64>> = ids
        .iter()
        .map(|&t| {
            toy.embed[t as usize * H..(t as usize + 1) * H]
                .iter()
                .map(|&x| x as f64)
                .collect()
        })
        .collect();
    for l in 0..L {
        let (wq, wk, wv) = (
            ln(l, "attn_q.weight"),
            ln(l, "attn_k.weight"),
            ln(l, "attn_v.weight"),
        );
        let (qn, kn) = (ln(l, "attn_q_norm.weight"), ln(l, "attn_k_norm.weight"));
        let ck: Vec<Vec<f64>> = ctx_t
            .iter()
            .enumerate()
            .map(|(p, t)| heads_norm_rope(&mv(&wk, HKV * D, t), &kn, p))
            .collect();
        let cv: Vec<Vec<f64>> = ctx_t.iter().map(|t| mv(&wv, HKV * D, t)).collect();
        let xn: Vec<Vec<f64>> = res
            .iter()
            .map(|r| rms(r, &ln(l, "attn_norm.weight")))
            .collect();
        let dy: Vec<Vec<f64>> = xn
            .iter()
            .map(|x| mv(&ln(l, "attn_conv_proj.weight"), PN, x))
            .collect();
        let base = ln(l, "attn_conv_base");
        let xc = conv(&xn, &dy, &base, 0);
        let q: Vec<Vec<f64>> = (0..b)
            .map(|j| heads_norm_rope(&mv(&wq, HQ * D, &xc[j]), &qn, start + j))
            .collect();
        let k: Vec<Vec<f64>> = (0..b)
            .map(|j| heads_norm_rope(&mv(&wk, HKV * D, &xc[j]), &kn, start + j))
            .collect();
        let v: Vec<Vec<f64>> = (0..b).map(|j| mv(&wv, HKV * D, &xc[j])).collect();
        let mut att = vec![vec![0.0; HQ * D]; b];
        for j in 0..b {
            for h in 0..HQ {
                let kh = h / (HQ / HKV);
                let mut keys: Vec<(&[f64], &[f64])> = Vec::new();
                let first = (start + j + 1).saturating_sub(WIN);
                for p in first..start {
                    keys.push((&ck[p][kh * D..(kh + 1) * D], &cv[p][kh * D..(kh + 1) * D]));
                }
                for i in 0..if causal { j + 1 } else { b } {
                    keys.push((&k[i][kh * D..(kh + 1) * D], &v[i][kh * D..(kh + 1) * D]));
                }
                let qh = &q[j][h * D..(h + 1) * D];
                let s: Vec<f64> = keys
                    .iter()
                    .map(|(kk, _)| {
                        qh.iter().zip(*kk).map(|(a, b)| a * b).sum::<f64>() / (D as f64).sqrt()
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..D {
                    att[j][h * D + d] = keys.iter().zip(&e).map(|((_, vv), p)| p / z * vv[d]).sum();
                }
            }
        }
        let o: Vec<Vec<f64>> = att
            .iter()
            .map(|a| mv(&ln(l, "attn_output.weight"), H, a))
            .collect();
        let fin = conv(&o, &dy, &base, 1);
        for j in 0..b {
            for c in 0..H {
                res[j][c] += fin[j][c];
            }
        }
        let xn: Vec<Vec<f64>> = res
            .iter()
            .map(|r| rms(r, &ln(l, "ffn_norm.weight")))
            .collect();
        let dy: Vec<Vec<f64>> = xn
            .iter()
            .map(|x| mv(&ln(l, "ffn_conv_proj.weight"), PN, x))
            .collect();
        let base = ln(l, "ffn_conv_base");
        let xc = conv(&xn, &dy, &base, 0);
        let hmid: Vec<Vec<f64>> = xc
            .iter()
            .map(|x| {
                let g = mv(&ln(l, "ffn_gate.weight"), I, x);
                let u = mv(&ln(l, "ffn_up.weight"), I, x);
                g.iter()
                    .zip(&u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect()
            })
            .collect();
        let dn: Vec<Vec<f64>> = hmid
            .iter()
            .map(|x| mv(&ln(l, "ffn_down.weight"), H, x))
            .collect();
        let fin = conv(&dn, &dy, &base, 1);
        for j in 0..b {
            for c in 0..H {
                res[j][c] += fin[j][c];
            }
        }
    }
    let hidden: Vec<Vec<f64>> = res
        .iter()
        .map(|r| rms(r, &toy.get("output_norm.weight")))
        .collect();
    let (sp, pc, sc) = (
        toy.get("selector.proj.weight"),
        toy.get("selector.pred_codebook"),
        toy.get("selector.succ_codebook"),
    );
    let head: Vec<f64> = toy.head.iter().map(|&x| x as f64).collect();
    let mut pred = ids[0] as usize;
    let (mut drafts, mut scores) = (Vec::new(), Vec::new());
    for hj in &hidden[1..b] {
        let logits = mv(&head, V, hj);
        let lf: Vec<f32> = logits.iter().map(|&x| x as f32).collect();
        let hp = mv(&sp, R, hj);
        let top = top_k(&lf, TOPK);
        let s: Vec<f64> = top
            .iter()
            .map(|&(t, _)| {
                logits[t as usize]
                    + (0..R)
                        .map(|r| pc[pred * R + r] * hp[r] * sc[t as usize * R + r])
                        .sum::<f64>()
            })
            .collect();
        let mut best = 0;
        for i in 1..s.len() {
            if s[i] > s[best] {
                best = i;
            }
        }
        pred = top[best].0 as usize;
        drafts.push(pred as u32);
        scores.push(s);
    }
    RefOut {
        hidden,
        drafts,
        scores,
    }
}

fn features(seed: u64, n: usize) -> Vec<Vec<f64>> {
    let mut g = Rng(seed);
    (0..n)
        .map(|_| g.vec(F, 1.0).into_iter().map(f64::from).collect())
        .collect()
}

fn flat(f: &[Vec<f64>]) -> Vec<f32> {
    f.iter().flatten().map(|&x| x as f32).collect()
}

#[test]
fn pass_matches_an_f64_reference() {
    for (seed, causal) in [(7u64, true), (11, true), (13, false)] {
        let toy = Toy::new(seed);
        let file = TmpFile::new(&format!("ref{seed}"), &toy.gguf(causal, 2));
        let m = GgufModel::open(&file.0).unwrap();
        let v = rustico_model::dflash::load(&m).unwrap();
        assert_eq!(v.config.causal, causal);
        assert_eq!(v.config.target_layers, TL.to_vec());
        let d = DFlash::new(&v).unwrap();
        // more context positions than the window: the oldest are out of every row's reach
        let start = 7;
        let feats = features(seed + 100, start);
        let mut ctx = d.context();
        d.observe_rows(&mut ctx, 0, &flat(&feats)).unwrap();
        let ids = [5u32, MASK, MASK, MASK];
        let out = d
            .pass(&mut ctx, &mut FakeTarget(&toy), &ids, start)
            .unwrap();
        let r = reference(&toy, &feats, &ids, start, causal);
        let mut worst = 0.0f64;
        for (j, row) in r.hidden.iter().enumerate() {
            for (c, &x) in row.iter().enumerate() {
                worst = worst.max((out.hidden[j * H + c] as f64 - x).abs());
            }
        }
        assert!(worst < 2e-4, "seed {seed}: hidden differs by {worst}");
        for (j, (cand, s)) in out.candidates.iter().zip(&r.scores).enumerate() {
            for ((_, _, sc), rs) in cand.iter().zip(s) {
                assert!(
                    (*sc as f64 - rs).abs() < 1e-3,
                    "seed {seed} row {j}: score {sc} vs {rs}"
                );
            }
        }
        assert_eq!(out.drafts, r.drafts, "seed {seed}");
    }
}

/// The products through a `Backend` (here the CPU one) give the reference's pass.
#[test]
fn a_backend_device_matches_the_host_pass() {
    for (seed, causal) in [(7u64, true), (13, false)] {
        let toy = Toy::new(seed);
        let file = TmpFile::new(&format!("dev{seed}"), &toy.gguf(causal, 2));
        let m = GgufModel::open(&file.0).unwrap();
        let v = rustico_model::dflash::load(&m).unwrap();
        let host = DFlash::new(&v).unwrap();
        let dev = DFlash::with_device(&v, OnBackend::new(crate::CpuBackend::new())).unwrap();
        let feats = flat(&features(seed + 100, 7));
        let ids = [5u32, MASK, MASK, MASK];
        let run = |obs: &dyn Fn(&mut super::Context),
                   pass: &dyn Fn(&mut super::Context) -> super::PassOut| {
            let mut ctx = host.context();
            obs(&mut ctx);
            pass(&mut ctx)
        };
        let want = run(&|c| host.observe_rows(c, 0, &feats).unwrap(), &|c| {
            host.pass(c, &mut FakeTarget(&toy), &ids, 7).unwrap()
        });
        // twice: the device buffers are reused (and grown) between products
        for _ in 0..2 {
            let got = run(&|c| dev.observe_rows(c, 0, &feats).unwrap(), &|c| {
                dev.pass(c, &mut FakeTarget(&toy), &ids, 7).unwrap()
            });
            let worst = got
                .hidden
                .iter()
                .zip(&want.hidden)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "seed {seed}: hidden differs by {worst}");
            assert_eq!(got.drafts, want.drafts, "seed {seed}");
        }
    }
}

#[test]
fn causal_rows_ignore_later_rows() {
    let toy = Toy::new(21);
    let file = TmpFile::new("causal", &toy.gguf(true, 2));
    let m = GgufModel::open(&file.0).unwrap();
    let d = DFlash::new(&rustico_model::dflash::load(&m).unwrap()).unwrap();
    let feats = flat(&features(3, 6));
    let run = |ids: &[u32]| {
        let mut ctx = d.context();
        d.observe_rows(&mut ctx, 0, &feats).unwrap();
        d.pass(&mut ctx, &mut FakeTarget(&toy), ids, 6).unwrap()
    };
    let (long, short) = (run(&[2, MASK, MASK, MASK]), run(&[2, MASK, MASK]));
    assert_eq!(&long.hidden[..3 * H], &short.hidden[..]);
    assert_eq!(&long.drafts[..2], &short.drafts[..]);
}

#[test]
fn the_context_replaces_drops_and_restarts() {
    let toy = Toy::new(5);
    let file = TmpFile::new("ctx", &toy.gguf(true, 2));
    let m = GgufModel::open(&file.0).unwrap();
    let d = DFlash::new(&rustico_model::dflash::load(&m).unwrap()).unwrap();
    let f = flat(&features(9, 9));
    let junk = flat(&features(99, 9));
    let ids = [3u32, MASK, MASK, MASK];
    let draft = |ctx: &mut super::Context| d.pass(ctx, &mut FakeTarget(&toy), &ids, 7).unwrap();
    let mut all = d.context();
    d.observe_rows(&mut all, 0, &f[..7 * F]).unwrap();
    let want = draft(&mut all);
    // in pieces, with a rejected tail written over and positions past the block start
    let mut p = d.context();
    d.observe_rows(&mut p, 0, &f[..3 * F]).unwrap();
    d.observe_rows(&mut p, 3, &junk[..5 * F]).unwrap();
    d.observe_rows(&mut p, 3, &f[3 * F..9 * F]).unwrap();
    assert_eq!(p.span(), (0, 9));
    let got = draft(&mut p);
    assert_eq!(p.span(), (0, 7));
    assert_eq!(got.hidden, want.hidden);
    assert_eq!(got.drafts, want.drafts);
    // a gap: the context restarts at the new rows
    let mut g = d.context();
    d.observe_rows(&mut g, 0, &junk[..2 * F]).unwrap();
    d.observe_rows(&mut g, 4, &f[4 * F..7 * F]).unwrap();
    assert_eq!(g.span(), (4, 7));
    let mut only = d.context();
    d.observe_rows(&mut only, 4, &f[4 * F..7 * F]).unwrap();
    assert_eq!(draft(&mut g).hidden, draft(&mut only).hidden);
}

#[test]
fn the_block_drafter_trait_drafts_a_chain() {
    let toy = Toy::new(8);
    let file = TmpFile::new("trait", &toy.gguf(true, 2));
    let m = GgufModel::open(&file.0).unwrap();
    let d = DFlash::new(&rustico_model::dflash::load(&m).unwrap()).unwrap();
    assert_eq!(d.block(), B);
    assert_eq!(d.target_layers(), &TL);
    let mut ctx = d.new_context();
    d.observe(&mut ctx, 0, &flat(&features(4, 5))).unwrap();
    let full = d.draft(&mut ctx, &mut FakeTarget(&toy), 6, 5, 16).unwrap();
    assert_eq!(full.tokens.len(), B - 1);
    let two = d.draft(&mut ctx, &mut FakeTarget(&toy), 6, 5, 2).unwrap();
    assert_eq!(two.tokens, full.tokens[..2]);
    assert!(
        d.draft(&mut ctx, &mut FakeTarget(&toy), 6, 5, 0)
            .unwrap()
            .tokens
            .is_empty()
    );
}

#[test]
fn configs_the_arithmetic_does_not_cover_are_refused() {
    let toy = Toy::new(1);
    let file = TmpFile::new("bad", &toy.gguf(true, 3));
    let m = GgufModel::open(&file.0).unwrap();
    let e = rustico_model::dflash::load(&m)
        .err()
        .expect("3 taps refused");
    assert!(e.to_string().contains("conv_kernel_size"), "{e}");
    let c = rustico_model::dflash::load(
        &GgufModel::open(&TmpFile::new("ok", &toy.gguf(true, 2)).0).unwrap(),
    )
    .unwrap()
    .config;
    assert!(c.check_target(H, V, 5).is_ok());
    assert!(
        c.check_target(H, V, 4).is_err(),
        "layer 3 has no layer after it"
    );
    assert!(c.check_target(H + 1, V, 8).is_err());
}

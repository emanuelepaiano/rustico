//! Sparse-attention kernels of the SYCL library (`qsa_select`, `qsa_attend`) against an f64
//! reference: the selected blocks are the set of `select_positions` (crates/rustico-backend/src/
//! host.rs: top `top_k / kpool` blocks by score, ties to the lowest block, then the tail), and the
//! attention over those cells matches within 1e-4. A token gives the same bits computed alone
//! (decode) and inside a batch of tokens (speculative verification). Skipped with the host stub:
//! the block kernels have none (D-042).
use rustico_sycl::{DeviceBuf, SyclDevice, is_stub};
use rustico_vulkan::testutil::Rng;

const KPOOL: usize = 4;
const TOP_K: usize = 2048;
const STRIDE: usize = TOP_K + KPOOL;
const N_HEAD: usize = 16;
const N_KV: usize = 2;
const HD: usize = 256;
const KVD: usize = N_KV * HD;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn floats(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut out = vec![0u8; 4 * n];
    b.read(&mut out).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn words(b: &DeviceBuf, n: usize) -> Vec<u32> {
    let mut out = vec![0u8; 4 * n];
    b.read(&mut out).unwrap();
    out.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn upload(dev: &SyclDevice, v: &[f32]) -> DeviceBuf {
    let b = dev.alloc(4 * v.len().max(4)).unwrap();
    if !v.is_empty() {
        b.write(&bytes(v)).unwrap();
    }
    b
}

/// The cells `select_positions` picks for position `pos` (as a sorted set) and the tail.
fn reference_cells(pos: usize, scores: &[f32]) -> (Vec<usize>, Vec<usize>) {
    let n_top = (TOP_K / KPOOL).min(scores.len());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut blocks: Vec<usize> = order[..n_top].to_vec();
    blocks.sort();
    let cells = blocks
        .iter()
        .flat_map(|&b| b * KPOOL..(b + 1) * KPOOL)
        .collect();
    let tail = (0..(pos + 1) % KPOOL).map(|k| pos - k).collect();
    (cells, tail)
}

/// Selects for tokens pos0 .. pos0 + n with `scores` (n × nbmax); returns (cells, count).
fn select(dev: &SyclDevice, scores: &[f32], pos0: usize, n: usize) -> (Vec<u32>, Vec<u32>) {
    let nbmax = ((pos0 + n) / KPOOL).max(1);
    let sb = upload(dev, scores);
    let cells = dev.alloc(4 * n * STRIDE).unwrap();
    let count = dev.alloc(4 * n).unwrap();
    dev.qsa_select(&sb, &cells, &count, pos0, KPOOL, TOP_K, nbmax, STRIDE, n)
        .unwrap();
    (words(&cells, n * STRIDE), words(&count, n))
}

fn scores_for(rng: &mut Rng, pos0: usize, n: usize, ties: bool) -> Vec<f32> {
    let nbmax = ((pos0 + n) / KPOOL).max(1);
    (0..n * nbmax)
        .map(|_| {
            let v = rng.f32().abs();
            // a few distinct values: many ties straddle the threshold
            if ties { (v * 8.0).floor() / 8.0 } else { v }
        })
        .collect()
}

#[test]
fn the_selection_is_the_reference_set_in_ascending_order() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // below the budget (every block), at it, above it; with and without ties
    for (pos0, n) in [
        (0, 1),
        (2, 3),
        (100, 1),
        (2047, 2),
        (2050, 1),
        (5000, 4),
        (16383, 1),
    ] {
        for ties in [false, true] {
            let nbmax = ((pos0 + n) / KPOOL).max(1);
            let scores = scores_for(&mut rng, pos0, n, ties);
            let (cells, count) = select(&dev, &scores, pos0, n);
            for t in 0..n {
                let pos = pos0 + t;
                let visible = (pos + 1) / KPOOL;
                let (want, tail) = reference_cells(pos, &scores[t * nbmax..t * nbmax + visible]);
                let got: Vec<usize> = cells[t * STRIDE..t * STRIDE + count[t] as usize]
                    .iter()
                    .map(|&c| c as usize)
                    .collect();
                assert_eq!(got.len(), want.len() + tail.len(), "pos {pos} ties {ties}");
                assert_eq!(&got[..want.len()], &want[..], "pos {pos} ties {ties}");
                assert_eq!(&got[want.len()..], &tail[..], "pos {pos} tail");
            }
        }
    }
}

/// f64 attention of token t over `cells`, gated.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    cells: &[u32],
    t: usize,
) -> Vec<f32> {
    let g = N_HEAD / N_KV;
    let scale = 1.0 / (HD as f64).sqrt();
    let mut out = vec![0f32; N_HEAD * HD];
    for h in 0..N_HEAD {
        let kvh = h / g;
        let qh = &q[(t * N_HEAD + h) * HD..][..HD];
        let lg: Vec<f64> = cells
            .iter()
            .map(|&c| {
                let kr = &k[c as usize * KVD + kvh * HD..][..HD];
                qh.iter()
                    .zip(kr)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = lg.iter().map(|x| (x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        for i in 0..HD {
            let a: f64 = cells
                .iter()
                .zip(&e)
                .map(|(&c, w)| w * v[c as usize * KVD + kvh * HD + i] as f64)
                .sum();
            let gi = gate[(t * N_HEAD + h) * HD + i] as f64;
            out[h * HD + i] = (a / s / (1.0 + (-gi).exp())) as f32;
        }
    }
    out
}

/// Runs select + attend for tokens pos0 .. pos0 + n over a cache of pos0 + n rows.
#[allow(clippy::too_many_arguments)]
fn attend(
    dev: &SyclDevice,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    scores: &[f32],
    pos0: usize,
    n: usize,
) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
    let nbmax = ((pos0 + n) / KPOOL).max(1);
    let sb = upload(dev, scores);
    let cells = dev.alloc(4 * n * STRIDE).unwrap();
    let count = dev.alloc(4 * n).unwrap();
    dev.qsa_select(&sb, &cells, &count, pos0, KPOOL, TOP_K, nbmax, STRIDE, n)
        .unwrap();
    let (qb, kb, vb, gb) = (
        upload(dev, q),
        upload(dev, k),
        upload(dev, v),
        upload(dev, gate),
    );
    let o = dev.alloc(4 * n * N_HEAD * HD).unwrap();
    let nsplit = SyclDevice::attend_splits(STRIDE, n);
    let part = dev.alloc(4 * n * N_HEAD * nsplit * (HD + 2)).unwrap();
    dev.qsa_attend(
        &qb, &kb, &vb, &cells, &count, &gb, &o, &part, N_HEAD, N_KV, HD, STRIDE, nsplit, n,
    )
    .unwrap();
    (
        floats(&o, n * N_HEAD * HD),
        words(&cells, n * STRIDE),
        words(&count, n),
    )
}

#[test]
fn attention_matches_the_reference_and_a_token_alone_gives_the_same_bits() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for (pos0, n) in [(0, 1), (9, 3), (700, 2), (5000, 5)] {
        let rows = pos0 + n;
        let k: Vec<f32> = (0..rows * KVD).map(|_| rng.f32()).collect();
        let v: Vec<f32> = (0..rows * KVD).map(|_| rng.f32()).collect();
        let q: Vec<f32> = (0..n * N_HEAD * HD).map(|_| rng.f32()).collect();
        let gate: Vec<f32> = (0..n * N_HEAD * HD).map(|_| rng.f32()).collect();
        let scores = scores_for(&mut rng, pos0, n, true);
        let (o, cells, count) = attend(&dev, &q, &k, &v, &gate, &scores, pos0, n);
        let nbmax = ((pos0 + n) / KPOOL).max(1);
        for t in 0..n {
            let ct = &cells[t * STRIDE..t * STRIDE + count[t] as usize];
            let want = reference_attention(&q, &k, &v, &gate, ct, t);
            let got = &o[t * N_HEAD * HD..(t + 1) * N_HEAD * HD];
            let err = want
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 1e-4, "pos {} err {err}", pos0 + t);
            // the same token alone, over the cache up to its own row
            let p = pos0 + t;
            let nb1 = ((p + 1) / KPOOL).max(1);
            let mut s1 = scores[t * nbmax..t * nbmax + nb1.min(nbmax)].to_vec();
            s1.resize(nb1, 0.0);
            let (o1, _, _) = attend(
                &dev,
                &q[t * N_HEAD * HD..(t + 1) * N_HEAD * HD],
                &k[..(p + 1) * KVD],
                &v[..(p + 1) * KVD],
                &gate[t * N_HEAD * HD..(t + 1) * N_HEAD * HD],
                &s1,
                p,
                1,
            );
            assert!(
                o1.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "pos {p}: decode and batch differ"
            );
        }
    }
}

#[test]
fn qsa_dense_mode_matches_reference_and_is_bit_identical_across_n() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x2026_5220);
    for (pos0, n) in [(0, 1), (9, 3), (700, 4)] {
        let rows = pos0 + n;
        let k: Vec<f32> = (0..rows * KVD).map(|_| rng.f32()).collect();
        let v: Vec<f32> = (0..rows * KVD).map(|_| rng.f32()).collect();
        let q: Vec<f32> = (0..n * N_HEAD * HD).map(|_| rng.f32()).collect();
        let gate: Vec<f32> = (0..n * N_HEAD * HD).map(|_| rng.f32()).collect();
        let (qb, kb, vb, gb) = (
            upload(&dev, &q),
            upload(&dev, &k),
            upload(&dev, &v),
            upload(&dev, &gate),
        );
        let o = dev.alloc(4 * n * N_HEAD * HD).unwrap();
        let nsplit = SyclDevice::attend_splits(STRIDE, n);
        let part = dev.alloc(4 * n * N_HEAD * nsplit * (HD + 2)).unwrap();
        dev.qsa_attend_dense(
            &qb, &kb, &vb, &gb, &o, &part, N_HEAD, N_KV, HD, STRIDE, nsplit, n, pos0,
        )
        .unwrap();
        let got_all = floats(&o, n * N_HEAD * HD);
        for t in 0..n {
            let p = pos0 + t;
            let cells: Vec<u32> = (0..=(p as u32)).collect();
            let want = reference_attention(&q, &k, &v, &gate, &cells, t);
            let got = &got_all[t * N_HEAD * HD..(t + 1) * N_HEAD * HD];
            let err = want
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 1e-4, "dense pos {p} err {err}");
            // Single-token dense decode must match batch token bit-for-bit!
            let q1 = upload(&dev, &q[t * N_HEAD * HD..(t + 1) * N_HEAD * HD]);
            let g1 = upload(&dev, &gate[t * N_HEAD * HD..(t + 1) * N_HEAD * HD]);
            let o1 = dev.alloc(4 * N_HEAD * HD).unwrap();
            let nsplit1 = SyclDevice::attend_splits(STRIDE, 1);
            let p1 = dev.alloc(4 * N_HEAD * nsplit1 * (HD + 2)).unwrap();
            dev.qsa_attend_dense(
                &q1, &kb, &vb, &g1, &o1, &p1, N_HEAD, N_KV, HD, STRIDE, nsplit1, 1, p,
            )
            .unwrap();
            let f1 = floats(&o1, N_HEAD * HD);
            assert!(
                f1.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "dense pos {p}: decode and batch differ"
            );
        }
    }
}

/// The prefill kernel (blocks shared by 8 tokens, bf16 on XMX) against the f64 reference: groups
/// that are full and not, positions with and without an incomplete block, ties in the scores, and
/// tokens that choose similar blocks or unrelated ones.
#[test]
fn sparse_prefill_matches_the_reference() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (pos0, n, similar) in [(2040, 21, false), (2563, 16, true), (5001, 27, false)] {
        let rows = pos0 + n;
        let mut fill = |len: usize| (0..len).map(|_| rng.f32()).collect::<Vec<f32>>();
        let (k, v) = (fill(rows * KVD), fill(rows * KVD));
        let (q, gate) = (fill(n * N_HEAD * HD), fill(n * N_HEAD * HD));
        let nbmax = rows / KPOOL;
        let mut scores = scores_for(&mut rng, pos0, n, true);
        if similar {
            let first = scores[..nbmax].to_vec();
            for (i, s) in scores.iter_mut().enumerate() {
                *s = 0.1 * *s + first[i % nbmax];
            }
        }
        let (exact, cells, count) = attend(&dev, &q, &k, &v, &gate, &scores, pos0, n);
        let cb = dev.alloc(4 * cells.len()).unwrap();
        cb.write(
            &cells
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let nb = dev.alloc(4 * n).unwrap();
        nb.write(
            &count
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let us = SyclDevice::union_stride(STRIDE, KPOOL);
        let un = dev.alloc(4 * n.div_ceil(8) * us).unwrap();
        let o = dev.alloc(4 * n * N_HEAD * HD).unwrap();
        let (qb, kb, vb, gb) = (
            upload(&dev, &q),
            upload(&dev, &k),
            upload(&dev, &v),
            upload(&dev, &gate),
        );
        dev.qsa_attend_sparse_prefill(
            &qb, &kb, &vb, &cb, &nb, &un, &gb, &o, N_HEAD, N_KV, HD, STRIDE, KPOOL, n, pos0,
        )
        .unwrap();
        // the lists: exactly the blocks of the 8 tokens' cells, ascending, each with its tokens
        let lists = words(&un, n.div_ceil(8) * us);
        for (g, list) in lists.chunks(us).enumerate() {
            let mut want = std::collections::BTreeMap::new();
            for t in 8 * g..(8 * g + 8).min(n) {
                for &c in &cells[t * STRIDE..t * STRIDE + count[t] as usize] {
                    *want.entry(c / KPOOL as u32).or_insert(0u32) |= 1 << (t % 8);
                }
            }
            let want: Vec<u32> = want.iter().map(|(b, m)| b << 8 | m).collect();
            assert_eq!(list[0] as usize, want.len(), "pos0 {pos0} group {g}");
            assert_eq!(&list[1..1 + want.len()], &want[..], "pos0 {pos0} group {g}");
        }
        let got = floats(&o, n * N_HEAD * HD);
        for t in 0..n {
            let ct = &cells[t * STRIDE..t * STRIDE + count[t] as usize];
            let want = reference_attention(&q, &k, &v, &gate, ct, t);
            let err = |o: &[f32]| {
                want.iter()
                    .zip(&o[t * N_HEAD * HD..])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            };
            assert!(err(&exact) < 1e-4, "f32 kernel, pos {}", pos0 + t);
            let e = err(&got);
            assert!(e < 4e-3, "pos {} err {e}", pos0 + t);
        }
    }
}

/// The tiled scores of prefill are those of the decode kernel (both f32), at every visible block.
#[test]
fn prefill_scores_match_the_decode_kernel() {
    if is_stub() {
        return;
    }
    let dev = SyclDevice::new(0).expect("device 0");
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let (heads, ihd) = (4usize, 128usize);
    for (pos0, n) in [(0usize, 37usize), (2050, 16), (2559, 71)] {
        let nbmax = (pos0 + n) / KPOOL;
        let mut fill = |len: usize| {
            (0..len)
                .map(|_| rng.f32() * 2.0 - 1.0)
                .collect::<Vec<f32>>()
        };
        let q = upload(&dev, &fill(n * heads * ihd));
        let pooled = upload(&dev, &fill(nbmax * ihd));
        let (a, b) = (
            upload(&dev, &vec![-1.0; n * nbmax]),
            upload(&dev, &vec![-1.0; n * nbmax]),
        );
        dev.qsa_scores(&q, &pooled, &a, pos0, heads, ihd, KPOOL, nbmax, n)
            .unwrap();
        dev.qsa_scores_prefill(&q, &pooled, &b, pos0, heads, ihd, KPOOL, nbmax, n)
            .unwrap();
        let (a, b) = (floats(&a, n * nbmax), floats(&b, n * nbmax));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() < 2e-6 * x.abs().max(1.0),
                "pos0 {pos0} at {i}: {x} {y}"
            );
        }
    }
}

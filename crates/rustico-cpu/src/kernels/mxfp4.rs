//! CPU kernels for the latent experts of NemoChonk: MXFP4 weights, Q8_0 activations.
//!
//! An MXFP4 block is one E8M0 scale byte and 32 4-bit values (byte `j`: low nibble value `j`,
//! high nibble value `j + 16`); a Q8_0 block is 32 `i8` with an f16 scale, so both block in step,
//! as in llama.cpp. Products are summed in integers over 4 values into 8 lanes, scaled and added
//! in f32; every implementation keeps that order and gives **bit-identical** results.
//!
//! [`LatentExperts`] runs `down_e · relu²(up_e · x)` for (expert, token) pairs on the pool.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::experts::{ExpertTensor, Out, Pair, prefetch};
use crate::reference::ggml_round::f16_round;
use crate::threads::ThreadPool;

/// Bytes of one MXFP4 block.
pub const BLOCK_BYTES: usize = 17;
/// Values of one block, weights and activations alike.
pub const BLOCK: usize = 32;
/// Twice the value of each E2M1 code; the block scale is halved to match.
const TABLE: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// 32 activations, `x ≈ d · qs`.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BlockQ8 {
    pub qs: [i8; BLOCK],
    pub d: f32,
}

/// `quantize_row_q8_0`: per block, `d = f16(amax / 127)` and nearest integers, ties to even. A
/// scale that rounds to zero gives a zero block. `x.len()` must be `out.len() · 32`.
pub fn quantize_q8(x: &[f32], out: &mut [BlockQ8]) {
    assert_eq!(x.len(), out.len() * BLOCK, "Q8_0: {} values", x.len());
    for (b, y) in x.chunks_exact(BLOCK).zip(out) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = f16_round(amax / 127.0);
        if d == 0.0 {
            *y = BlockQ8::default();
            continue;
        }
        let id = 127.0 / amax;
        for (q, &v) in y.qs.iter_mut().zip(b) {
            *q = (v * id).round_ties_even() as i8;
        }
        y.d = d;
    }
}

/// `2^(e − 128)`: half the E8M0 scale `e`.
#[inline]
fn half_scale(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits((e as u32 - 1) << 23)
    }
}

/// Dot product of one weight row with the activations.
pub type Dot = fn(row: &[u8], y: &[BlockQ8]) -> f32;

fn reduce(acc: [f32; 8]) -> f32 {
    acc.iter().sum()
}

fn add_block(acc: &mut [f32; 8], w: &[u8], y: &BlockQ8) {
    let s = half_scale(w[0]) * y.d;
    for (l, a) in acc.iter_mut().enumerate() {
        let mut sum = 0i32;
        for i in 4 * l..4 * l + 4 {
            let byte = w[1 + i % 16];
            let code = if i < 16 { byte & 0x0f } else { byte >> 4 };
            sum += TABLE[code as usize] as i32 * y.qs[i] as i32;
        }
        *a += sum as f32 * s;
    }
}

/// The reference.
pub fn dot_scalar(row: &[u8], y: &[BlockQ8]) -> f32 {
    assert_eq!(row.len(), y.len() * BLOCK_BYTES);
    let mut acc = [0f32; 8];
    for (w, y) in row.chunks_exact(BLOCK_BYTES).zip(y) {
        add_block(&mut acc, w, y);
    }
    reduce(acc)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{BLOCK_BYTES, BlockQ8, TABLE, half_scale, reduce};

    /// The 32 values of a block, in order.
    #[target_feature(enable = "avx2")]
    fn values(w: &[u8]) -> __m256i {
        assert!(w.len() >= BLOCK_BYTES);
        // SAFETY: 16 bytes at offsets 1..17 of `w`, checked above; TABLE has 16 bytes.
        let (b, t) = unsafe {
            (
                _mm_loadu_si128(w.as_ptr().add(1).cast()),
                _mm_loadu_si128(TABLE.as_ptr().cast()),
            )
        };
        let low = _mm_set1_epi8(0x0f);
        let idx = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(b, 4), low),
            _mm_and_si128(b, low),
        );
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(t), idx)
    }

    #[target_feature(enable = "avx2")]
    fn activations(y: &BlockQ8) -> __m256i {
        // SAFETY: `qs` is 32 bytes.
        unsafe { _mm256_loadu_si256(y.qs.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn block(acc: __m256, w: &[u8], y: &BlockQ8) -> __m256 {
        let v = values(w);
        // |w| · (q with the sign of w): at most 2 · 12 · 127, no saturation
        let p = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(activations(y), v));
        let sums = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
        let s = _mm256_set1_ps(half_scale(w[0]) * y.d);
        _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(sums), s))
    }

    #[target_feature(enable = "avx2")]
    fn finish(acc: __m256) -> f32 {
        let mut a = [0f32; 8];
        // SAFETY: `a` holds 8 f32.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc) };
        reduce(a)
    }

    #[target_feature(enable = "avx2")]
    pub fn dot_avx2(row: &[u8], y: &[BlockQ8]) -> f32 {
        assert_eq!(row.len(), y.len() * BLOCK_BYTES);
        let mut acc = _mm256_setzero_ps();
        for (w, y) in row.chunks_exact(BLOCK_BYTES).zip(y) {
            acc = block(acc, w, y);
        }
        finish(acc)
    }

    /// Two blocks per vector, VNNI.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub fn dot_avx512(row: &[u8], y: &[BlockQ8]) -> f32 {
        assert_eq!(row.len(), y.len() * BLOCK_BYTES);
        let mut acc = _mm256_setzero_ps();
        let pairs = y.len() / 2;
        for i in 0..pairs {
            let w = &row[2 * i * BLOCK_BYTES..(2 * i + 2) * BLOCK_BYTES];
            let (a, b) = (&y[2 * i], &y[2 * i + 1]);
            let v = _mm512_inserti64x4(
                _mm512_castsi256_si512(values(w)),
                values(&w[BLOCK_BYTES..]),
                1,
            );
            let q = _mm512_inserti64x4(_mm512_castsi256_si512(activations(a)), activations(b), 1);
            let sq = _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(v), _mm512_setzero_si512(), q);
            let sums = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(v), sq);
            let s = _mm512_mask_blend_ps(
                0xff00,
                _mm512_set1_ps(half_scale(w[0]) * a.d),
                _mm512_set1_ps(half_scale(w[BLOCK_BYTES]) * b.d),
            );
            let p = _mm512_mul_ps(_mm512_cvtepi32_ps(sums), s);
            // the first block, then the second: the order of the scalar code
            acc = _mm256_add_ps(acc, _mm512_castps512_ps256(p));
            let high = _mm512_extractf64x4_pd(_mm512_castps_pd(p), 1);
            acc = _mm256_add_ps(acc, _mm256_castpd_ps(high));
        }
        if y.len() % 2 == 1 {
            acc = block(acc, &row[2 * pairs * BLOCK_BYTES..], &y[y.len() - 1]);
        }
        finish(acc)
    }
}

/// The implementations this CPU can run, fastest first; the scalar one is always last.
pub fn implementations() -> Vec<(&'static str, Dot)> {
    let mut v: Vec<(&'static str, Dot)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if super::avx512::available() {
            // SAFETY: the features of `dot_avx512` were detected.
            v.push(("avx512", |r, y| unsafe { x86::dot_avx512(r, y) }));
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected.
            v.push(("avx2", |r, y| unsafe { x86::dot_avx2(r, y) }));
        }
    }
    v.push(("scalar", dot_scalar));
    v
}

/// ReLU with a tanh soft clamp at `limit` (none if 0), then squared, as llama.cpp.
#[inline]
pub fn relu_sqr(v: f32, limit: f32) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    let c = if limit > 0.0 {
        limit * (v / limit).tanh()
    } else {
        v
    };
    c * c
}

/// Rows claimed at a time.
const TILE: usize = 32;
/// Rows prefetched ahead.
const PREFETCH_ROWS: usize = 4;

/// The rows of expert `e` (`rb` bytes each).
fn expert<'a>(t: &ExpertTensor<'a>, e: u32, rb: usize) -> &'a [u8] {
    let size = t.rows * rb;
    &t.data[e as usize * size..(e as usize + 1) * size]
}

#[derive(Default)]
struct Work {
    xq: Vec<BlockQ8>,
    h: Vec<f32>,
    hq: Vec<BlockQ8>,
}

pub struct LatentExperts {
    pool: ThreadPool,
    dot: Dot,
    name: &'static str,
    work: Mutex<Work>,
}

impl LatentExperts {
    pub fn new(pool: ThreadPool) -> Self {
        let (name, dot) = implementations()[0];
        Self {
            pool,
            dot,
            name,
            work: Mutex::new(Work::default()),
        }
    }

    pub fn implementation(&self) -> &'static str {
        self.name
    }

    /// Runs one stage of `rows` output rows per pair: `f(pair, row)` into `out[pair·rows + row]`.
    fn stage(
        &self,
        pairs: usize,
        rows: usize,
        out: Out<f32>,
        f: &(dyn Fn(usize, usize) -> f32 + Sync),
    ) {
        let tiles = rows.div_ceil(TILE);
        let next = AtomicUsize::new(0);
        self.pool.run(&|_, _| {
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= pairs * tiles {
                    break;
                }
                let (p, r0) = (t / tiles, (t % tiles) * TILE);
                for r in r0..(r0 + TILE).min(rows) {
                    // SAFETY: `(p, r)` belongs to this tile only, and the buffer holds
                    // `pairs · rows` values.
                    unsafe { *out.at(p * rows + r) = f(p, r) };
                }
            }
        });
    }

    /// For each pair: `out[slot] = down_e · relu²(up_e · x[token])`. `x` is tokens × latent, `out`
    /// slots × latent; the slots must be distinct. `up` has `hidden` rows of `latent` columns,
    /// `down` the reverse, both MXFP4.
    pub fn run(
        &self,
        up: &ExpertTensor<'_>,
        down: &ExpertTensor<'_>,
        relu_clamp: f32,
        x: &[f32],
        pairs: &[Pair],
        out: &mut [f32],
    ) {
        if pairs.is_empty() {
            return;
        }
        let (latent, hidden) = (up.cols, up.rows);
        assert!(down.cols == hidden && down.rows == latent, "expert shapes");
        let (bl, bh) = (latent / BLOCK, hidden / BLOCK);
        let (rbu, rbd) = (bl * BLOCK_BYTES, bh * BLOCK_BYTES);
        let tokens = x.len() / latent;
        let slots = out.len() / latent;
        let mut seen = vec![false; slots];
        for p in pairs {
            assert!((p.token as usize) < tokens, "token out of range");
            let s = &mut seen[p.slot as usize];
            assert!(!*s, "slot used twice");
            *s = true;
        }

        let mut w = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let Work { xq, h, hq } = &mut *w;
        xq.resize(tokens * bl, BlockQ8::default());
        quantize_q8(&x[..tokens * latent], xq);
        h.resize(pairs.len() * hidden, 0.0);
        hq.resize(pairs.len() * bh, BlockQ8::default());

        let dot = self.dot;
        let row = |w: &[u8], r: usize, rb: usize, rows: usize| {
            if r + PREFETCH_ROWS < rows {
                prefetch(&w[(r + PREFETCH_ROWS) * rb..(r + PREFETCH_ROWS + 1) * rb]);
            }
        };

        self.stage(pairs.len(), hidden, Out(h.as_mut_ptr()), &|p, r| {
            let (w, t) = (expert(up, pairs[p].expert, rbu), pairs[p].token as usize);
            row(w, r, rbu, hidden);
            relu_sqr(
                dot(&w[r * rbu..(r + 1) * rbu], &xq[t * bl..(t + 1) * bl]),
                relu_clamp,
            )
        });
        for (h, q) in h.chunks_exact(hidden).zip(hq.chunks_exact_mut(bh)) {
            quantize_q8(h, q);
        }
        let out = Out(out.as_mut_ptr());
        let next = AtomicUsize::new(0);
        let tiles = latent.div_ceil(TILE);
        self.pool.run(&|_, _| {
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= pairs.len() * tiles {
                    break;
                }
                let (p, r0) = (t / tiles, (t % tiles) * TILE);
                let w = expert(down, pairs[p].expert, rbd);
                for r in r0..(r0 + TILE).min(latent) {
                    row(w, r, rbd, latent);
                    let v = dot(&w[r * rbd..(r + 1) * rbd], &hq[p * bh..(p + 1) * bh]);
                    // SAFETY: the slots are distinct and in range (checked above), and `(slot, r)`
                    // belongs to this tile only.
                    unsafe { *out.at(pairs[p].slot as usize * latent + r) = v };
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use rustico_gguf::GgmlType;

    use super::*;
    use crate::reference::ggml_round::q8_0;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn weights(s: &mut u64, blocks: usize) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * BLOCK_BYTES);
        for _ in 0..blocks {
            w.push(115 + (rng(s) % 12) as u8);
            w.extend((0..16).map(|_| rng(s) as u8));
        }
        w
    }

    /// Ordinary values, plus a zero block and a block of values whose scale rounds to zero.
    fn activations(s: &mut u64, blocks: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..blocks * BLOCK)
            .map(|_| (rng(s) % 2001) as f32 / 250.0 - 4.0)
            .collect();
        if blocks > 2 {
            x[BLOCK..2 * BLOCK].fill(0.0);
            x[2 * BLOCK..3 * BLOCK].fill(0.0);
            x[2 * BLOCK] = 1e-44;
        }
        x
    }

    #[test]
    fn activations_quantize_like_the_reference() {
        let x = activations(&mut 7, 8);
        let mut q = vec![BlockQ8::default(); 8];
        quantize_q8(&x, &mut q);
        let got: Vec<f32> = q
            .iter()
            .flat_map(|b| b.qs.iter().map(move |&v| v as f32 * b.d))
            .collect();
        assert_eq!(got, q8_0(&x));
    }

    #[test]
    fn every_implementation_matches_the_scalar_one() {
        let mut s = 11u64;
        for blocks in [1, 2, 3, 24, 128] {
            let w = weights(&mut s, blocks);
            let mut q = vec![BlockQ8::default(); blocks];
            quantize_q8(&activations(&mut s, blocks), &mut q);
            let want = dot_scalar(&w, &q);
            for (name, dot) in implementations() {
                assert_eq!(
                    dot(&w, &q).to_bits(),
                    want.to_bits(),
                    "{name}, {blocks} blocks"
                );
            }
        }
    }

    #[test]
    fn scalar_dot_matches_the_dequantized_values() {
        let mut s = 13u64;
        let w = weights(&mut s, 16);
        let x = activations(&mut s, 16);
        let mut q = vec![BlockQ8::default(); 16];
        quantize_q8(&x, &mut q);
        let mut wf = vec![0f32; 16 * BLOCK];
        rustico_quant::dequantize(GgmlType::MXFP4, &w, &mut wf).unwrap();
        let want: f64 = wf
            .iter()
            .zip(q8_0(&x))
            .map(|(&a, b)| a as f64 * b as f64)
            .sum();
        let got = dot_scalar(&w, &q) as f64;
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }

    #[test]
    fn experts_match_a_direct_computation() {
        let (latent, hidden, n_expert, limit) = (96usize, 160usize, 4usize, 16.0f32);
        let mut s = 17u64;
        let up = weights(&mut s, n_expert * hidden * latent / BLOCK);
        let down = weights(&mut s, n_expert * latent * hidden / BLOCK);
        let x = activations(&mut s, 2 * latent / BLOCK);
        let tensor = |rows, cols, data| ExpertTensor {
            ty: GgmlType::MXFP4,
            rows,
            cols,
            data,
        };
        let (u, d) = (
            tensor(hidden, latent, &up[..]),
            tensor(latent, hidden, &down[..]),
        );
        let pairs: Vec<Pair> = [(2, 0), (0, 1), (2, 1), (3, 0)]
            .iter()
            .enumerate()
            .map(|(slot, &(expert, token))| Pair {
                expert,
                token,
                slot: slot as u32,
            })
            .collect();
        let dot = |row: &[u8], v: &[f32]| {
            let mut w = vec![0f32; v.len()];
            rustico_quant::dequantize(GgmlType::MXFP4, row, &mut w).unwrap();
            w.iter()
                .zip(v)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32
        };
        let mut first: Option<Vec<f32>> = None;
        for threads in [1, 3] {
            let cpu = LatentExperts::new(ThreadPool::new(threads, None));
            let mut out = vec![0f32; pairs.len() * latent];
            cpu.run(&u, &d, limit, &x, &pairs, &mut out);
            for p in &pairs {
                let (e, t) = (p.expert as usize, p.token as usize);
                let xq = q8_0(&x[t * latent..(t + 1) * latent]);
                let rbu = latent / BLOCK * BLOCK_BYTES;
                let h: Vec<f32> = (0..hidden)
                    .map(|r| {
                        let at = (e * hidden + r) * rbu;
                        relu_sqr(dot(&up[at..at + rbu], &xq), limit)
                    })
                    .collect();
                let hq = q8_0(&h);
                let rbd = hidden / BLOCK * BLOCK_BYTES;
                let got = &out[p.slot as usize * latent..][..latent];
                let want: Vec<f32> = (0..latent)
                    .map(|r| dot(&down[(e * latent + r) * rbd..][..rbd], &hq))
                    .collect();
                let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() <= 1e-5 * scale, "{a} vs {b}");
                }
            }
            // the split over threads changes nothing
            assert_eq!(*first.get_or_insert(out.clone()), out);
        }
    }
}

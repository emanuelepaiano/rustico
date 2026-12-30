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

/// Added to the table to make it unsigned for `vpdpbusd`.
const OFFSET: i8 = 12;

/// `−12 · Σ qs` of every group of four activations of a block: pre-negated so it feeds directly as
/// the initial accumulator of `vpdpbusd` (eliminating a vector subtraction per pair).
pub type Correction = [i32; 8];

fn correction(y: &BlockQ8) -> Correction {
    std::array::from_fn(|l| {
        -y.qs[4 * l..4 * l + 4]
            .iter()
            .map(|&q| q as i32 * OFFSET as i32)
            .sum::<i32>()
    })
}

/// Four consecutive weight rows against the same activations.
pub type Dot4 = fn(rows: &[u8], y: &[BlockQ8], c: &[Correction]) -> [f32; 4];

/// Eight consecutive weight rows against the same activations (2× less activation load, higher ILP).
pub type Dot8 = fn(rows: &[u8], y: &[BlockQ8], c: &[Correction]) -> [f32; 8];

/// Four consecutive weight rows against up to 4 activation vectors (decodes weights once).
pub type Dot4Multi = fn(rows: &[u8], ys: &[&[BlockQ8]], cs: &[&[Correction]], out: &mut [[f32; 4]]);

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
        if y.d == 0.0 {
            continue;
        }
        add_block(&mut acc, w, y);
    }
    reduce(acc)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{BLOCK_BYTES, BlockQ8, Correction, OFFSET, TABLE, half_scale, reduce};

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
            if y.d == 0.0 {
                continue;
            }
            acc = block(acc, w, y);
        }
        finish(acc)
    }

    /// Four rows at once, a block of two rows per vector: each row's sums are added in the
    /// scalar code's order, so the results are the same bits.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub fn dot4_avx512(rows: &[u8], y: &[BlockQ8], c: &[Correction]) -> [f32; 4] {
        let rb = y.len() * BLOCK_BYTES;
        assert!(rows.len() == 4 * rb && c.len() == y.len());
        let table: [i8; 16] = std::array::from_fn(|i| TABLE[i] + OFFSET);
        // SAFETY: `table` is 16 bytes.
        let table = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(table.as_ptr().cast()) });
        let low = _mm512_set1_epi8(0x0f);
        let mut acc = [_mm512_setzero_ps(); 2];
        let p = rows.as_ptr();
        for (b, (y, c)) in y.iter().zip(c).enumerate() {
            if y.d == 0.0 {
                continue;
            }
            let q = _mm512_broadcast_i64x4(activations(y));
            // SAFETY: 32 bytes.
            let c = _mm512_broadcast_i64x4(unsafe { _mm256_loadu_si256(c.as_ptr().cast()) });
            for (pair, acc) in acc.iter_mut().enumerate() {
                let at = 2 * pair * rb + b * BLOCK_BYTES;
                // SAFETY: rows `2 pair` and `2 pair + 1` of block `b` are `BLOCK_BYTES` bytes
                // inside `rows` (length checked above).
                let (h0, h1, codes) = unsafe {
                    let (a, z) = (p.add(at), p.add(at + rb));
                    let codes = _mm256_loadu2_m128i(z.add(1).cast(), a.add(1).cast());
                    (*a, *z, codes)
                };
                // [a low, b low, a high, b high] → [a low, a high, b low, b high]
                let wide = _mm512_castsi256_si512(codes);
                let both = _mm512_inserti64x4(wide, _mm256_srli_epi16(codes, 4), 1);
                let idx = _mm512_and_si512(_mm512_shuffle_i64x2(both, both, 0b11_01_10_00), low);
                let w = _mm512_shuffle_epi8(table, idx);
                let sums = _mm512_dpbusd_epi32(c, w, q);
                let s = _mm512_mask_blend_ps(
                    0xff00,
                    _mm512_set1_ps(half_scale(h0) * y.d),
                    _mm512_set1_ps(half_scale(h1) * y.d),
                );
                *acc = _mm512_add_ps(*acc, _mm512_mul_ps(_mm512_cvtepi32_ps(sums), s));
            }
        }
        let [a, b] = acc.map(|v| {
            let high = _mm512_extractf64x4_pd(_mm512_castps_pd(v), 1);
            [
                finish(_mm512_castps512_ps256(v)),
                finish(_mm256_castpd_ps(high)),
            ]
        });
        [a[0], a[1], b[0], b[1]]
    }

    /// Eight consecutive rows at once (4 × `__m512` accumulators): halves activation loads and
    /// hides DDR4 latency across 8 independent row streams. Bit-identical to [`dot_scalar`].
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub fn dot8_avx512(rows: &[u8], y: &[BlockQ8], c: &[Correction]) -> [f32; 8] {
        let rb = y.len() * BLOCK_BYTES;
        assert!(rows.len() == 8 * rb && c.len() == y.len());
        let table: [i8; 16] = std::array::from_fn(|i| TABLE[i] + OFFSET);
        // SAFETY: `table` is 16 bytes.
        let table = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(table.as_ptr().cast()) });
        let low = _mm512_set1_epi8(0x0f);
        let mut acc = [_mm512_setzero_ps(); 4];
        let p = rows.as_ptr();
        for (b, (y, c)) in y.iter().zip(c).enumerate() {
            if y.d == 0.0 {
                continue;
            }
            let q = _mm512_broadcast_i64x4(activations(y));
            // SAFETY: 32 bytes.
            let c = _mm512_broadcast_i64x4(unsafe { _mm256_loadu_si256(c.as_ptr().cast()) });
            for (pair, acc) in acc.iter_mut().enumerate() {
                let at = 2 * pair * rb + b * BLOCK_BYTES;
                // SAFETY: rows `2*pair` and `2*pair + 1` of block `b` are inside `rows` (checked).
                let (h0, h1, codes) = unsafe {
                    let (a, z) = (p.add(at), p.add(at + rb));
                    let codes = _mm256_loadu2_m128i(z.add(1).cast(), a.add(1).cast());
                    (*a, *z, codes)
                };
                let wide = _mm512_castsi256_si512(codes);
                let both = _mm512_inserti64x4(wide, _mm256_srli_epi16(codes, 4), 1);
                let idx = _mm512_and_si512(_mm512_shuffle_i64x2(both, both, 0b11_01_10_00), low);
                let w = _mm512_shuffle_epi8(table, idx);
                let sums = _mm512_dpbusd_epi32(c, w, q);
                let s = _mm512_mask_blend_ps(
                    0xff00,
                    _mm512_set1_ps(half_scale(h0) * y.d),
                    _mm512_set1_ps(half_scale(h1) * y.d),
                );
                *acc = _mm512_add_ps(*acc, _mm512_mul_ps(_mm512_cvtepi32_ps(sums), s));
            }
        }
        let mut out = [0.0f32; 8];
        for (i, v) in acc.into_iter().enumerate() {
            let high = _mm512_extractf64x4_pd(_mm512_castps_pd(v), 1);
            out[2 * i] = finish(_mm512_castps512_ps256(v));
            out[2 * i + 1] = finish(_mm256_castpd_ps(high));
        }
        out
    }

    /// Four consecutive rows against `M` activation vectors (`M <= 4`): decodes each MXFP4 weight
    /// block once and runs `dpbusd` against all `M` tokens in registers. Bit-identical to calling
    /// [`dot4_avx512`] for each token.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    unsafe fn dot4_multi_const<const M: usize>(
        rows: &[u8],
        ys: &[&[BlockQ8]],
        cs: &[&[Correction]],
        out: &mut [[f32; 4]],
    ) {
        let nb = ys[0].len();
        let rb = nb * BLOCK_BYTES;
        assert!(rows.len() == 4 * rb && ys.len() == M && cs.len() == M && out.len() == M);
        let table: [i8; 16] = std::array::from_fn(|i| TABLE[i] + OFFSET);
        // SAFETY: `table` is 16 bytes.
        let table = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(table.as_ptr().cast()) });
        let low = _mm512_set1_epi8(0x0f);
        let mut acc = [[_mm512_setzero_ps(); 2]; M];
        let p = rows.as_ptr();
        for b in 0..nb {
            if ys.iter().all(|y| y[b].d == 0.0) {
                continue;
            }
            // Load and decode the 4 weight rows once for block `b`.
            let mut w_pair = [_mm512_setzero_si512(); 2];
            let mut h_pair = [(0.0f32, 0.0f32); 2];
            for pair in 0..2 {
                let at = 2 * pair * rb + b * BLOCK_BYTES;
                // SAFETY: rows `2*pair` and `2*pair + 1` of block `b` are inside `rows` (checked).
                let (h0, h1, codes) = unsafe {
                    let (a, z) = (p.add(at), p.add(at + rb));
                    let codes = _mm256_loadu2_m128i(z.add(1).cast(), a.add(1).cast());
                    (*a, *z, codes)
                };
                let wide = _mm512_castsi256_si512(codes);
                let both = _mm512_inserti64x4(wide, _mm256_srli_epi16(codes, 4), 1);
                let idx = _mm512_and_si512(_mm512_shuffle_i64x2(both, both, 0b11_01_10_00), low);
                w_pair[pair] = _mm512_shuffle_epi8(table, idx);
                h_pair[pair] = (half_scale(h0), half_scale(h1));
            }
            for m in 0..M {
                let y = &ys[m][b];
                let q = _mm512_broadcast_i64x4(activations(y));
                // SAFETY: `cs[m][b]` is 32 bytes.
                let c =
                    _mm512_broadcast_i64x4(unsafe { _mm256_loadu_si256(cs[m][b].as_ptr().cast()) });
                for pair in 0..2 {
                    let sums = _mm512_dpbusd_epi32(c, w_pair[pair], q);
                    let (s0, s1) = h_pair[pair];
                    let s = _mm512_mask_blend_ps(
                        0xff00,
                        _mm512_set1_ps(s0 * y.d),
                        _mm512_set1_ps(s1 * y.d),
                    );
                    acc[m][pair] =
                        _mm512_add_ps(acc[m][pair], _mm512_mul_ps(_mm512_cvtepi32_ps(sums), s));
                }
            }
        }
        for m in 0..M {
            let [a, b] = acc[m].map(|v| {
                let high = _mm512_extractf64x4_pd(_mm512_castps_pd(v), 1);
                [
                    finish(_mm512_castps512_ps256(v)),
                    finish(_mm256_castpd_ps(high)),
                ]
            });
            out[m] = [a[0], a[1], b[0], b[1]];
        }
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub fn dot4_multi_avx512(
        rows: &[u8],
        ys: &[&[BlockQ8]],
        cs: &[&[Correction]],
        out: &mut [[f32; 4]],
    ) {
        // SAFETY: AVX-512 VNNI target features are enabled on this function.
        unsafe {
            match ys.len() {
                4 => dot4_multi_const::<4>(rows, ys, cs, out),
                3 => dot4_multi_const::<3>(rows, ys, cs, out),
                2 => dot4_multi_const::<2>(rows, ys, cs, out),
                1 => out[0] = dot4_avx512(rows, ys[0], cs[0]),
                _ => {
                    for ((y, c), o) in ys.iter().zip(cs).zip(out) {
                        *o = dot4_avx512(rows, y, c);
                    }
                }
            }
        }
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

/// The four-row kernel, if this CPU has one.
pub fn implementation4() -> Option<Dot4> {
    #[cfg(target_arch = "x86_64")]
    if super::avx512::available() {
        // SAFETY: the features of `dot4_avx512` were detected.
        return Some(|r, y, c| unsafe { x86::dot4_avx512(r, y, c) });
    }
    None
}

/// The eight-row kernel, if this CPU has one.
pub fn implementation8() -> Option<Dot8> {
    #[cfg(target_arch = "x86_64")]
    if super::avx512::available() {
        // SAFETY: the features of `dot8_avx512` were detected.
        return Some(|r, y, c| unsafe { x86::dot8_avx512(r, y, c) });
    }
    None
}

/// The four-row multi-token kernel (up to 4 tokens per weight decode), if this CPU has one.
pub fn implementation4_multi() -> Option<Dot4Multi> {
    #[cfg(target_arch = "x86_64")]
    if super::avx512::available() {
        // SAFETY: the features of `dot4_multi_avx512` were detected.
        return Some(|r, ys, cs, out| unsafe { x86::dot4_multi_avx512(r, ys, cs, out) });
    }
    None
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

/// Rows claimed at a time in `down` (`TILE`) and `up` (`TILE_UP`, 4 Q8_0 blocks per tile to cut
/// atomic contention 4× and engage the DDR4 hardware prefetcher).
const TILE: usize = 32;
const TILE_UP: usize = 128;
/// Rows prefetched ahead.
const PREFETCH_ROWS: usize = 8;

/// The rows of expert `e` (`rb` bytes each).
fn expert<'a>(t: &ExpertTensor<'a>, e: u32, rb: usize) -> &'a [u8] {
    let size = t.rows * rb;
    &t.data[e as usize * size..(e as usize + 1) * size]
}

#[derive(Default)]
struct Work {
    xq: Vec<BlockQ8>,
    xc: Vec<Correction>,
    hq: Vec<BlockQ8>,
    hc: Vec<Correction>,
}

pub struct LatentExperts {
    pool: ThreadPool,
    dot: Dot,
    dot4: Option<Dot4>,
    dot8: Option<Dot8>,
    dot4_multi: Option<Dot4Multi>,
    name: &'static str,
    work: Mutex<Work>,
}

impl LatentExperts {
    pub fn new(pool: ThreadPool) -> Self {
        let (name, dot) = implementations()[0];
        Self {
            pool,
            dot,
            dot4: implementation4(),
            dot8: implementation8(),
            dot4_multi: implementation4_multi(),
            name,
            work: Mutex::new(Work::default()),
        }
    }

    pub fn implementation(&self) -> &'static str {
        self.name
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
        self.run_beside(up, down, relu_clamp, x, pairs, out, &mut || {});
    }

    /// [`Self::run`] with the calling thread going through `beside` (once) before it joins the
    /// workers, already busy with the experts.
    #[allow(clippy::too_many_arguments)]
    pub fn run_beside(
        &self,
        up: &ExpertTensor<'_>,
        down: &ExpertTensor<'_>,
        relu_clamp: f32,
        x: &[f32],
        pairs: &[Pair],
        out: &mut [f32],
        beside: &mut dyn FnMut(),
    ) {
        if pairs.is_empty() {
            beside();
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
        let Work { xq, xc, hq, hc } = &mut *w;
        xq.resize(tokens * bl, BlockQ8::default());
        quantize_q8(&x[..tokens * latent], xq);
        xc.clear();
        xc.extend(xq.iter().map(correction));
        hq.resize(pairs.len() * bh, BlockQ8::default());
        hc.resize(pairs.len() * bh, [0; 8]);

        let (dot, dot4, dot8, dot4_multi) = (self.dot, self.dot4, self.dot8, self.dot4_multi);
        // rows `r0..r1` of the matrix `w` against `q`, each handed to `put`
        let tile = |w: &[u8],
                    rb: usize,
                    rows: usize,
                    (r0, r1): (usize, usize),
                    q: &[BlockQ8],
                    c: &[Correction],
                    put: &mut dyn FnMut(usize, f32)| {
            let ahead = |r: usize| {
                if r + PREFETCH_ROWS < rows {
                    prefetch(&w[(r + PREFETCH_ROWS) * rb..(r + PREFETCH_ROWS + 1) * rb]);
                }
            };
            let mut r = r0;
            if let Some(dot8) = dot8 {
                while r + 8 <= r1 {
                    (r..r + 8).for_each(ahead);
                    let v = dot8(&w[r * rb..(r + 8) * rb], q, c);
                    v.into_iter().enumerate().for_each(|(i, v)| put(r + i, v));
                    r += 8;
                }
            }
            if let Some(dot4) = dot4 {
                while r + 4 <= r1 {
                    (r..r + 4).for_each(ahead);
                    let v = dot4(&w[r * rb..(r + 4) * rb], q, c);
                    v.into_iter().enumerate().for_each(|(i, v)| put(r + i, v));
                    r += 4;
                }
            }
            for r in r..r1 {
                ahead(r);
                put(r, dot(&w[r * rb..(r + 1) * rb], q));
            }
        };
        // Same as `tile`, decoding each 4-row weight block once for `m` (2..=4) tokens at a time.
        let tile_multi = |w: &[u8],
                          rb: usize,
                          rows: usize,
                          (r0, r1): (usize, usize),
                          ys: &[&[BlockQ8]],
                          cs: &[&[Correction]],
                          put: &mut dyn FnMut(usize, usize, f32)| {
            let m = ys.len();
            let ahead = |r: usize| {
                if r + PREFETCH_ROWS < rows {
                    prefetch(&w[(r + PREFETCH_ROWS) * rb..(r + PREFETCH_ROWS + 1) * rb]);
                }
            };
            let mut r = r0;
            if let Some(dot4_m) = dot4_multi {
                let mut res = [[0.0f32; 4]; 4];
                while r + 4 <= r1 {
                    (r..r + 4).for_each(ahead);
                    dot4_m(&w[r * rb..(r + 4) * rb], ys, cs, &mut res[..m]);
                    for (k, vals) in res.iter().take(m).enumerate() {
                        for (i, &v) in vals.iter().enumerate() {
                            put(k, r + i, v);
                        }
                    }
                    r += 4;
                }
            }
            for r in r..r1 {
                ahead(r);
                for (k, q) in ys.iter().enumerate() {
                    put(k, r, dot(&w[r * rb..(r + 1) * rb], q));
                }
            }
        };
        // The pairs of one expert go together: a thread takes a tile of its rows and runs it
        // for every token that uses it, so the weights come from RAM once.
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        order.sort_unstable_by_key(|&p| pairs[p].expert);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| pairs[a].expert == pairs[b].expert)
            .collect();

        // Single-barrier pipeline (`up` → `down`): each `up` tile is `TILE_UP = 128` rows (4
        // consecutive `BLOCK = 32` Q8_0 blocks) computed in L1/registers. As soon as all `up` tiles
        // of an expert group finish, workers immediately claim its `down` tiles without waiting
        // for `beside` (device enqueueing) to return.
        const _: () = assert!(TILE == BLOCK && TILE_UP.is_multiple_of(BLOCK));
        let n_groups = groups.len();
        let up_tiles = hidden.div_ceil(TILE_UP);
        let down_tiles = latent.div_ceil(TILE);
        let total_up = n_groups * up_tiles;
        let next_up = AtomicUsize::new(0);
        let up_done: Vec<AtomicUsize> = (0..n_groups).map(|_| AtomicUsize::new(0)).collect();
        let down_next: Vec<AtomicUsize> = (0..n_groups).map(|_| AtomicUsize::new(0)).collect();
        let down_done = AtomicUsize::new(0);
        let total_down = n_groups * down_tiles;

        let hqp = Out(hq.as_mut_ptr());
        let hcp = Out(hc.as_mut_ptr());
        let out = Out(out.as_mut_ptr());

        self.pool.run_beside(
            &|_, _| {
                loop {
                    let t = next_up.fetch_add(1, Ordering::Relaxed);
                    if t < total_up {
                        let g = t / up_tiles;
                        let r0 = (t % up_tiles) * TILE_UP;
                        let r_end = (r0 + TILE_UP).min(hidden);
                        let grp = groups[g];
                        let w = expert(up, pairs[grp[0]].expert, rbu);
                        if grp.len() > 1 && dot4_multi.is_some() {
                            for chunk in grp.chunks(4) {
                                let m = chunk.len();
                                let mut ys: [&[BlockQ8]; 4] = [&[]; 4];
                                let mut cs: [&[Correction]; 4] = [&[]; 4];
                                for (k, &p) in chunk.iter().enumerate() {
                                    let tok = pairs[p].token as usize;
                                    ys[k] = &xq[tok * bl..(tok + 1) * bl];
                                    cs[k] = &xc[tok * bl..(tok + 1) * bl];
                                }
                                let mut b0 = r0;
                                while b0 < r_end {
                                    let b1 = (b0 + BLOCK).min(r_end);
                                    let mut bufs = [[0.0f32; BLOCK]; 4];
                                    tile_multi(
                                        w,
                                        rbu,
                                        hidden,
                                        (b0, b1),
                                        &ys[..m],
                                        &cs[..m],
                                        &mut |k, r, v| {
                                            bufs[k][r - b0] = relu_sqr(v, relu_clamp);
                                        },
                                    );
                                    for (k, &p) in chunk.iter().enumerate() {
                                        let mut blk = BlockQ8::default();
                                        quantize_q8(&bufs[k], std::slice::from_mut(&mut blk));
                                        let corr = correction(&blk);
                                        let idx = p * bh + b0 / BLOCK;
                                        // SAFETY: `(p, b0 / BLOCK)` belongs to this tile only.
                                        unsafe {
                                            *hqp.at(idx) = blk;
                                            *hcp.at(idx) = corr;
                                        }
                                    }
                                    b0 = b1;
                                }
                            }
                        } else {
                            for &p in grp {
                                let tok = pairs[p].token as usize;
                                let q = &xq[tok * bl..(tok + 1) * bl];
                                let c = &xc[tok * bl..(tok + 1) * bl];
                                let mut b0 = r0;
                                while b0 < r_end {
                                    let b1 = (b0 + BLOCK).min(r_end);
                                    let mut buf = [0.0f32; BLOCK];
                                    tile(w, rbu, hidden, (b0, b1), q, c, &mut |r, v| {
                                        buf[r - b0] = relu_sqr(v, relu_clamp);
                                    });
                                    let mut blk = BlockQ8::default();
                                    quantize_q8(&buf, std::slice::from_mut(&mut blk));
                                    let corr = correction(&blk);
                                    let idx = p * bh + b0 / BLOCK;
                                    // SAFETY: `(p, b0 / BLOCK)` belongs to this tile only, and
                                    // `hq`/`hc` hold `pairs.len() * bh` elements.
                                    unsafe {
                                        *hqp.at(idx) = blk;
                                        *hcp.at(idx) = corr;
                                    }
                                    b0 = b1;
                                }
                            }
                        }
                        up_done[g].fetch_add(1, Ordering::Release);
                        continue;
                    }
                    if down_done.load(Ordering::Acquire) >= total_down {
                        break;
                    }
                    let mut did_work = false;
                    for g in 0..n_groups {
                        if up_done[g].load(Ordering::Acquire) < up_tiles {
                            continue;
                        }
                        let dt = down_next[g].fetch_add(1, Ordering::Relaxed);
                        if dt < down_tiles {
                            let r0 = dt * TILE;
                            let range = (r0, (r0 + TILE).min(latent));
                            let grp = groups[g];
                            let w = expert(down, pairs[grp[0]].expert, rbd);
                            if grp.len() > 1 && dot4_multi.is_some() {
                                for chunk in grp.chunks(4) {
                                    let m = chunk.len();
                                    let mut ys: [&[BlockQ8]; 4] = [&[]; 4];
                                    let mut cs: [&[Correction]; 4] = [&[]; 4];
                                    for (k, &p) in chunk.iter().enumerate() {
                                        // SAFETY: `up_done[g] == up_tiles` with Release/Acquire
                                        // guarantees all `hq`/`hc` blocks of group `g` are ready.
                                        unsafe {
                                            ys[k] = std::slice::from_raw_parts(hqp.at(p * bh), bh);
                                            cs[k] = std::slice::from_raw_parts(hcp.at(p * bh), bh);
                                        }
                                    }
                                    tile_multi(
                                        w,
                                        rbd,
                                        latent,
                                        range,
                                        &ys[..m],
                                        &cs[..m],
                                        &mut |k, r, v| {
                                            let slot = pairs[chunk[k]].slot as usize;
                                            // SAFETY: slots are distinct and in range, `(slot, r)`
                                            // belongs to this tile only.
                                            unsafe { *out.at(slot * latent + r) = v }
                                        },
                                    );
                                }
                            } else {
                                for &p in grp {
                                    // SAFETY: `up_done[g] == up_tiles` with Release/Acquire
                                    // guarantees all `hq`/`hc` blocks of group `g` are ready.
                                    let (q, c) = unsafe {
                                        (
                                            std::slice::from_raw_parts(hqp.at(p * bh), bh),
                                            std::slice::from_raw_parts(hcp.at(p * bh), bh),
                                        )
                                    };
                                    tile(w, rbd, latent, range, q, c, &mut |r, v| {
                                        // SAFETY: the slots are distinct and in range (checked
                                        // above), and `(slot, r)` belongs to this tile only.
                                        unsafe { *out.at(pairs[p].slot as usize * latent + r) = v }
                                    });
                                }
                            }
                            down_done.fetch_add(1, Ordering::Release);
                            did_work = true;
                            break;
                        }
                    }
                    if !did_work {
                        if down_done.load(Ordering::Acquire) >= total_down {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
            },
            beside,
        );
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
    fn the_four_row_kernel_matches_the_scalar_one() {
        let Some(dot4) = implementation4() else {
            return;
        };
        let mut s = 19u64;
        for blocks in [1, 3, 24, 128] {
            let w = weights(&mut s, 4 * blocks);
            let mut q = vec![BlockQ8::default(); blocks];
            quantize_q8(&activations(&mut s, blocks), &mut q);
            let c: Vec<Correction> = q.iter().map(correction).collect();
            let got = dot4(&w, &q, &c);
            for (r, row) in w.chunks_exact(blocks * BLOCK_BYTES).enumerate() {
                let want = dot_scalar(row, &q);
                assert_eq!(got[r].to_bits(), want.to_bits(), "row {r}, {blocks} blocks");
            }
        }
    }

    #[test]
    fn the_eight_row_kernel_matches_the_scalar_one() {
        let Some(dot8) = implementation8() else {
            return;
        };
        let mut s = 29u64;
        for blocks in [1, 3, 24, 128] {
            let w = weights(&mut s, 8 * blocks);
            let mut q = vec![BlockQ8::default(); blocks];
            quantize_q8(&activations(&mut s, blocks), &mut q);
            let c: Vec<Correction> = q.iter().map(correction).collect();
            let got = dot8(&w, &q, &c);
            for (r, row) in w.chunks_exact(blocks * BLOCK_BYTES).enumerate() {
                let want = dot_scalar(row, &q);
                assert_eq!(got[r].to_bits(), want.to_bits(), "row {r}, {blocks} blocks");
            }
        }
    }

    #[test]
    fn the_four_row_multi_token_kernel_matches_the_scalar_one() {
        let Some(dot4_m) = implementation4_multi() else {
            return;
        };
        let mut s = 23u64;
        for blocks in [1, 3, 24, 128] {
            let w = weights(&mut s, 4 * blocks);
            let qs: Vec<Vec<BlockQ8>> = (0..4)
                .map(|_| {
                    let mut q = vec![BlockQ8::default(); blocks];
                    quantize_q8(&activations(&mut s, blocks), &mut q);
                    q
                })
                .collect();
            let cs: Vec<Vec<Correction>> = qs
                .iter()
                .map(|q| q.iter().map(correction).collect())
                .collect();
            for m in 1..=4 {
                let y_refs: Vec<&[BlockQ8]> = qs[..m].iter().map(Vec::as_slice).collect();
                let c_refs: Vec<&[Correction]> = cs[..m].iter().map(Vec::as_slice).collect();
                let mut got = vec![[0.0f32; 4]; m];
                dot4_m(&w, &y_refs, &c_refs, &mut got);
                for tok in 0..m {
                    for (r, row) in w.chunks_exact(blocks * BLOCK_BYTES).enumerate() {
                        let want = dot_scalar(row, &qs[tok]);
                        assert_eq!(
                            got[tok][r].to_bits(),
                            want.to_bits(),
                            "m={m} tok={tok} row={r} blocks={blocks}"
                        );
                    }
                }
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

//! AVX-512 Q8_K dot products (F + BW + VL + VNNI): two 32-value sub-blocks per 512-bit vector.
//! The integer sums of [`super::scalar`] again, after `ggml_vec_dot_*_q8_K` in
//! `ggml/src/ggml-cpu/arch/x86/quants.c` (llama.cpp, MIT, commit 5c28615b8), so the results are
//! **bit-identical** to the scalar ones.
//!
//! Against [`super::avx2`]:
//! - the signs of the IQ types are a 64-bit mask register (the sign bytes as they are, or the
//!   `ksigns` lookups) applied with one masked subtract, instead of the byte shuffle and compare
//!   that expand them;
//! - VNNI `vpdpwssd` fuses the sub-block scales and the accumulation (`maddubs` then
//!   `dpwssd`); IQ1_M uses `vpdpbusd` on the grid shifted to unsigned (`g + 1 ∈ {0, 1, 2}`,
//!   minus the sum of the activations);
//! - the grid rows of a pair of sub-blocks come in one 512-bit gather.
//!
//! The K types are in [`super::kquants`].
//!
//! VBMI (`vpermb`) is not needed: no IQ grid fits in a 64-byte table, and the sign masks need no
//! byte permutation.

use rustico_gguf::GgmlType;

use super::{BlockQ8K, DotFn, DotMultiFn};

/// The CPU has the features of these kernels, and `RUSTICO_NO_AVX512` is not set (it forces
/// the AVX2 kernels, for comparisons).
pub fn available() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTICO_NO_AVX512").is_none() && detected())
}

/// Whether `avx512vpopcntdq` is also available (computes 7-bit IQ sign masks via `vpopcntd`
/// instead of 8 scalar table lookups; ported from Strata `iq_avx512.cpp`, MIT).
fn has_vpopcntdq() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            available() && std::is_x86_feature_detected!("avx512vpopcntdq")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

fn detected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_fn(_: GgmlType) -> Option<DotFn> {
    None
}

#[cfg(not(target_arch = "x86_64"))]
pub fn dot_multi_fn(_: GgmlType) -> Option<DotMultiFn> {
    None
}

#[cfg(target_arch = "x86_64")]
pub fn dot_fn(ty: GgmlType) -> Option<DotFn> {
    if !available() {
        return None;
    }
    let pop = has_vpopcntdq();
    Some(match ty {
        GgmlType::IQ2_XXS if pop => x86::iq2_xxs_pop,
        GgmlType::IQ2_XS if pop => x86::iq2_xs_pop,
        GgmlType::IQ3_XXS if pop => x86::iq3_xxs_pop,
        GgmlType::IQ2_XXS => x86::iq2_xxs,
        GgmlType::IQ2_XS => x86::iq2_xs,
        GgmlType::IQ2_S => x86::iq2_s,
        GgmlType::IQ3_XXS => x86::iq3_xxs,
        GgmlType::IQ3_S => x86::iq3_s,
        GgmlType::IQ1_M => x86::iq1_m,
        // SAFETY (the three): `available` checked every feature of the kernels.
        GgmlType::Q4_K => |r, y| unsafe { one(super::kquants::q4_k, r, y) },
        GgmlType::Q5_K => |r, y| unsafe { one(super::kquants::q5_k, r, y) },
        GgmlType::Q6_K => |r, y| unsafe { one(super::kquants::q6_k, r, y) },
        _ => return None,
    })
}

/// A multi-token kernel on one token.
///
/// # Safety
/// The CPU must have the features `f` needs.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn one(f: unsafe fn(&[u8], &[&[BlockQ8K]], &mut [f32]), row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut out = [0f32];
    // SAFETY: the caller's.
    unsafe { f(row, &[y], &mut out) };
    out[0]
}

/// Multi-token decode-once AVX-512 kernels (K3.1, ported from Strata `iq_avx512.cpp`, MIT):
/// decodes each 64-value sub-block pair ONCE and dots against up to 8 tokens in registers,
/// producing bit-identical results to single-token `dot_fn` and `scalar`.
#[cfg(target_arch = "x86_64")]
pub fn dot_multi_fn(ty: GgmlType) -> Option<DotMultiFn> {
    if !available() {
        return None;
    }
    let pop = has_vpopcntdq();
    Some(match ty {
        GgmlType::IQ2_XXS if pop => x86::iq2_xxs_multi_pop,
        GgmlType::IQ2_XS if pop => x86::iq2_xs_multi_pop,
        GgmlType::IQ3_XXS if pop => x86::iq3_xxs_multi_pop,
        GgmlType::IQ2_XXS => x86::iq2_xxs_multi,
        GgmlType::IQ2_XS => x86::iq2_xs_multi,
        GgmlType::IQ2_S => x86::iq2_s_multi,
        GgmlType::IQ3_XXS => x86::iq3_xxs_multi,
        GgmlType::IQ3_S => x86::iq3_s_multi,
        GgmlType::IQ1_M => x86::iq1_m_multi,
        // SAFETY (the three): `available` checked every feature of the kernels.
        GgmlType::Q4_K => |r, y, o| unsafe { super::kquants::q4_k(r, y, o) },
        GgmlType::Q5_K => |r, y, o| unsafe { super::kquants::q5_k(r, y, o) },
        GgmlType::Q6_K => |r, y, o| unsafe { super::kquants::q6_k(r, y, o) },
        _ => return None,
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::super::scalar::{self, B_IQ1_M, B_IQ2_S, B_IQ2_XS, B_IQ2_XXS, B_IQ3_S, B_IQ3_XXS};
    use super::*;
    use rustico_quant::tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    };

    /// Safe single-token entry points: [`super::dot_fn`] hands them out only after checking CPU
    /// features.
    macro_rules! entry {
        ($name:ident, $imp:ident) => {
            pub(super) fn $name(row: &[u8], y: &[BlockQ8K]) -> f32 {
                let mut out = [0.0f32; 1];
                // SAFETY: only reachable through `dot_fn`, which checked required AVX-512 features.
                unsafe { $imp::<1>(row, &[y], &mut out) };
                out[0]
            }
        };
    }

    /// Safe multi-token entry points: dispatches `1..=8` tokens per decode pass, chunking larger
    /// batches in groups of 8.
    macro_rules! entry_multi {
        ($name:ident, $imp:ident) => {
            pub(super) fn $name(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
                debug_assert_eq!(ys.len(), out.len());
                let mut t0 = 0;
                while t0 < ys.len() {
                    let rem = ys.len() - t0;
                    let k = rem.min(8);
                    let ysub = &ys[t0..t0 + k];
                    let osub = &mut out[t0..t0 + k];
                    // SAFETY: only reachable through `dot_multi_fn`, which checked required
                    // AVX-512 features; `ysub` and `osub` have exact length `k`.
                    unsafe {
                        match k {
                            1 => $imp::<1>(row, ysub, osub),
                            2 => $imp::<2>(row, ysub, osub),
                            3 => $imp::<3>(row, ysub, osub),
                            4 => $imp::<4>(row, ysub, osub),
                            5 => $imp::<5>(row, ysub, osub),
                            6 => $imp::<6>(row, ysub, osub),
                            7 => $imp::<7>(row, ysub, osub),
                            _ => $imp::<8>(row, ysub, osub),
                        }
                    }
                    t0 += k;
                }
            }
        };
    }

    entry!(iq2_xxs, iq2_xxs_512);
    entry!(iq2_xs, iq2_xs_512);
    entry!(iq2_s, iq2_s_512);
    entry!(iq3_xxs, iq3_xxs_512);
    entry!(iq3_s, iq3_s_512);
    entry!(iq1_m, iq1_m_512);
    entry!(iq2_xxs_pop, iq2_xxs_pop_512);
    entry!(iq2_xs_pop, iq2_xs_pop_512);
    entry!(iq3_xxs_pop, iq3_xxs_pop_512);

    entry_multi!(iq2_xxs_multi, iq2_xxs_512);
    entry_multi!(iq2_xs_multi, iq2_xs_512);
    entry_multi!(iq2_s_multi, iq2_s_512);
    entry_multi!(iq3_xxs_multi, iq3_xxs_512);
    entry_multi!(iq3_s_multi, iq3_s_512);
    entry_multi!(iq1_m_multi, iq1_m_512);
    entry_multi!(iq2_xxs_multi_pop, iq2_xxs_pop_512);
    entry_multi!(iq2_xs_multi_pop, iq2_xs_pop_512);
    entry_multi!(iq3_xxs_multi_pop, iq3_xxs_pop_512);

    /// The 64 activations of sub-blocks 2k and 2k + 1.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn q8_pair(y: &BlockQ8K, k: usize) -> __m512i {
        // SAFETY: `qs` has 256 bytes and k < 4: the 64 bytes at 64·k are in bounds.
        unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(64 * k) as *const _) }
    }

    /// Negates the bytes of `q8` whose bit is set in `signs` (bit i ↔ byte i).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn apply_signs(q8: __m512i, signs: u64) -> __m512i {
        _mm512_mask_sub_epi8(q8, signs, _mm512_setzero_si512(), q8)
    }

    /// `x` in the 4 lanes of a 64-bit word (i16).
    #[inline]
    fn rep16(x: i32) -> i64 {
        (x as u16 as u64 * 0x0001_0001_0001_0001) as i64
    }

    /// i16 scales of the 4 groups of 16 values of a sub-block pair.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn scales4(a: i32, b: i32, c: i32, d: i32) -> __m512i {
        let (a, b, c, d) = (rep16(a), rep16(b), rep16(c), rep16(d));
        _mm512_set_epi64(d, d, c, c, b, b, a, a)
    }

    /// `acc += (g ⋅ q8 per pair of bytes) · scale` (u8 grid × signed activations, exact: the
    /// grids are ≤ 62, so the i16 pair sums never saturate).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn dot_scaled(acc: __m512i, g: __m512i, q8: __m512i, sc: __m512i) -> __m512i {
        _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(g, q8), sc)
    }

    /// The sign bytes of a sub-block from 4 seven-bit `ksigns` indices packed in `aux`.
    #[inline]
    fn ksigns4(aux: u32) -> u64 {
        (0..4).fold(0, |a, l| {
            a | (KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u64) << (8 * l)
        })
    }

    /// Eight 7-bit sign indices -> 64-bit sign mask via `vpopcntd` (`ksigns_iq2xs[i] = i |
    /// parity(i) << 7`; ported from Strata `iq_avx512.cpp`, MIT).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx512vpopcntdq")]
    fn sign_mask_from_idx(si: __m256i) -> u64 {
        let par = _mm256_slli_epi32(
            _mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)),
            7,
        );
        _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))) as u64
    }

    /// Unpacks 4 seven-bit fields from `lo4` and 4 from `hi4` into 8 i32 lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sign_idx_xxs(lo4: u32, hi4: u32) -> __m256i {
        let w = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_set1_epi32(lo4 as i32)),
            _mm_set1_epi32(hi4 as i32),
        );
        _mm256_and_si256(
            _mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)),
            _mm256_set1_epi32(127),
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
    unsafe fn iq2_xxs_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ2XXS_GRID.as_ptr() as *const i64;
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ2_XXS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 66 bytes; sub-blocks 2k, 2k + 1 at 2 + 16·k; indices < 256.
                unsafe {
                    let q = xp.add(2 + 16 * k);
                    let a0 = (q.add(4) as *const u32).read_unaligned();
                    let a1 = (q.add(12) as *const u32).read_unaligned();
                    let i0 = (q as *const u32).read_unaligned() as u64;
                    let i1 = (q.add(8) as *const u32).read_unaligned() as u64;
                    let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((i0 | i1 << 32) as i64));
                    let g = _mm512_i32gather_epi64::<8>(idx, grid);
                    let signs = ksigns4(a0) | ksigns4(a1) << 32;
                    let (l0, l1) = (2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1);
                    let sc = scales4(l0, l0, l1, l1);
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.125 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vpopcntdq,avx2,fma")]
    unsafe fn iq2_xxs_pop_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ2XXS_GRID.as_ptr() as *const i64;
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ2_XXS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 66 bytes; sub-blocks 2k, 2k + 1 at 2 + 16·k; indices < 256.
                unsafe {
                    let q = xp.add(2 + 16 * k);
                    let a0 = (q.add(4) as *const u32).read_unaligned();
                    let a1 = (q.add(12) as *const u32).read_unaligned();
                    let i0 = (q as *const u32).read_unaligned() as u64;
                    let i1 = (q.add(8) as *const u32).read_unaligned() as u64;
                    let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((i0 | i1 << 32) as i64));
                    let g = _mm512_i32gather_epi64::<8>(idx, grid);
                    let signs = sign_mask_from_idx(sign_idx_xxs(a0, a1));
                    let (l0, l1) = (2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1);
                    let sc = scales4(l0, l0, l1, l1);
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.125 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
    unsafe fn iq2_xs_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ2XS_GRID.as_ptr() as *const i64;
        let m511 = _mm256_set1_epi32(511);
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ2_XS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 74 bytes: qs at 2 (32 u16), scales at 66 (8); indices < 512.
                unsafe {
                    let q2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(xp.add(2 + 16 * k) as *const _));
                    let g = _mm512_i32gather_epi64::<8>(_mm256_and_si256(q2, m511), grid);
                    let mut qa = [0u32; 8];
                    _mm256_storeu_si256(qa.as_mut_ptr() as *mut _, _mm256_srli_epi32(q2, 9));
                    let signs = (0..8).fold(0u64, |a, l| {
                        a | (KSIGNS_IQ2XS[qa[l] as usize] as u64) << (8 * l)
                    });
                    let (s0, s1) = (*xp.add(66 + 2 * k), *xp.add(67 + 2 * k));
                    let ls = |s: u8| 2 * s as i32 + 1;
                    let sc = scales4(ls(s0 & 0xf), ls(s0 >> 4), ls(s1 & 0xf), ls(s1 >> 4));
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.125 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vpopcntdq,avx2,fma")]
    unsafe fn iq2_xs_pop_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ2XS_GRID.as_ptr() as *const i64;
        let m511 = _mm256_set1_epi32(511);
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ2_XS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 74 bytes: qs at 2 (32 u16), scales at 66 (8); indices < 512.
                unsafe {
                    let q2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(xp.add(2 + 16 * k) as *const _));
                    let g = _mm512_i32gather_epi64::<8>(_mm256_and_si256(q2, m511), grid);
                    let signs = sign_mask_from_idx(_mm256_srli_epi32(q2, 9));
                    let (s0, s1) = (*xp.add(66 + 2 * k), *xp.add(67 + 2 * k));
                    let ls = |s: u8| 2 * s as i32 + 1;
                    let sc = scales4(ls(s0 & 0xf), ls(s0 >> 4), ls(s1 & 0xf), ls(s1 >> 4));
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.125 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
    unsafe fn iq2_s_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ2S_GRID.as_ptr() as *const i64;
        let shift = _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2);
        let m300 = _mm256_set1_epi32(0x300);
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ2_S).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 82 bytes: qs at 2 (32), signs at 34 (32), qh at 66 (8),
                // scales at 74 (8); indices < 1024.
                unsafe {
                    let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(xp.add(2 + 8 * k) as *const _));
                    let (h0, h1) = (*xp.add(66 + 2 * k) as i32, *xp.add(67 + 2 * k) as i32);
                    let hi = _mm256_and_si256(
                        _mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1), shift),
                        m300,
                    );
                    let g = _mm512_i32gather_epi64::<8>(_mm256_or_si256(lo, hi), grid);
                    let signs = (xp.add(34 + 8 * k) as *const u64).read_unaligned();
                    let (s0, s1) = (*xp.add(74 + 2 * k), *xp.add(75 + 2 * k));
                    let ls = |s: u8| 1 + 2 * s as i32;
                    let sc = scales4(ls(s0 & 0xf), ls(s0 >> 4), ls(s1 & 0xf), ls(s1 >> 4));
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.125 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
    unsafe fn iq3_xxs_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ3XXS_GRID.as_ptr() as *const i32;
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ3_XXS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 98 bytes: grid indices at 2 (64 bytes), signs+scales at 66
                // (8 u32); indices < 256.
                unsafe {
                    let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(xp.add(2 + 16 * k) as *const _));
                    let g = _mm512_i32gather_epi32::<4>(idx, grid);
                    let a0 = (xp.add(66 + 8 * k) as *const u32).read_unaligned();
                    let a1 = (xp.add(70 + 8 * k) as *const u32).read_unaligned();
                    let signs = ksigns4(a0) | ksigns4(a1) << 32;
                    let (l0, l1) = (2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1);
                    let sc = scales4(l0, l0, l1, l1);
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.25 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vpopcntdq,avx2,fma")]
    unsafe fn iq3_xxs_pop_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ3XXS_GRID.as_ptr() as *const i32;
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ3_XXS).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 98 bytes: grid indices at 2 (64 bytes), signs+scales at 66
                // (8 u32); indices < 256.
                unsafe {
                    let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(xp.add(2 + 16 * k) as *const _));
                    let g = _mm512_i32gather_epi32::<4>(idx, grid);
                    let a0 = (xp.add(66 + 8 * k) as *const u32).read_unaligned();
                    let a1 = (xp.add(70 + 8 * k) as *const u32).read_unaligned();
                    let signs = sign_mask_from_idx(sign_idx_xxs(a0, a1));
                    let (l0, l1) = (2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1);
                    let sc = scales4(l0, l0, l1, l1);
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        for t in 0..NT {
            out[t] = 0.25 * sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
    unsafe fn iq3_s_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ3S_GRID.as_ptr() as *const i32;
        let m256 = _mm512_set1_epi32(256);
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ3_S).enumerate() {
            let dx = scalar::f16(x, 0);
            let xp = x.as_ptr();
            let mut acc = [_mm512_setzero_si512(); NT];
            for k in 0..4 {
                // SAFETY: a block has 110 bytes: qs at 2 (64), qh at 66 (8), signs at 74 (32),
                // scales at 106 (4); indices < 512.
                unsafe {
                    let lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(xp.add(2 + 16 * k) as *const _));
                    let mask = (*xp.add(66 + 2 * k) as u16) | ((*xp.add(67 + 2 * k) as u16) << 8);
                    let idx = _mm512_mask_add_epi32(lo, mask, lo, m256);
                    let g = _mm512_i32gather_epi32::<4>(idx, grid);
                    let signs = (xp.add(74 + 8 * k) as *const u64).read_unaligned();
                    let s = *xp.add(106 + k);
                    let (l0, l1) = (2 * (s & 0xf) as i32 + 1, 2 * (s >> 4) as i32 + 1);
                    let sc = scales4(l0, l0, l1, l1);
                    for t in 0..NT {
                        let q8 = apply_signs(q8_pair(&ys[t][bi], k), signs);
                        acc[t] = dot_scaled(acc[t], g, q8, sc);
                    }
                }
            }
            for t in 0..NT {
                sumf[t] += (dx * ys[t][bi].d) * _mm512_reduce_add_epi32(acc[t]) as f32;
            }
        }
        out[..NT].copy_from_slice(&sumf[..NT]);
    }

    /// `x` in the 2 lanes of a 64-bit word (i32).
    #[inline]
    fn rep32(x: i32) -> i64 {
        (x as u32 as u64 * 0x0000_0001_0000_0001) as i64
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,bmi2")]
    unsafe fn iq1_m_512<const NT: usize>(row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let grid = IQ1S_GRID.as_ptr() as *const i64;
        let ones = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let dup = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, -1, -1, -1, -1, -1, -1, -1, -1);
        let shift = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
        let m700 = _mm256_set1_epi32(0x700);
        let dbit = _mm256_setr_epi32(8, 0x80, 8, 0x80, 8, 0x80, 8, 0x80);
        let mut sumf = [0f32; NT];
        for (bi, x) in row.chunks_exact(B_IQ1_M).enumerate() {
            let xp = x.as_ptr();
            let mut acc1 = [zero; NT];
            let mut acc2 = [zero; NT];
            for k in 0..4 {
                // SAFETY: a block has 56 bytes: qs at 0 (32), qh at 32 (16), scales at 48 (8);
                // indices are 11 bits (< 2048).
                unsafe {
                    let qs = _mm256_cvtepu8_epi32(_mm_loadl_epi64(xp.add(8 * k) as *const _));
                    let qh4 =
                        _mm_cvtsi32_si128((xp.add(32 + 4 * k) as *const i32).read_unaligned());
                    let h = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(qh4, dup));
                    let idx =
                        _mm256_or_si256(qs, _mm256_and_si256(_mm256_sllv_epi32(h, shift), m700));
                    let g = _mm512_add_epi8(_mm512_i32gather_epi64::<8>(idx, grid), ones);
                    let neg = _mm256_cmpeq_epi32_mask(_mm256_and_si256(h, dbit), dbit) as u32;
                    let neg = (_pdep_u32(neg, 0x5555) * 3) as u16;
                    let w = (xp.add(48 + 2 * k) as *const u16).read_unaligned() as i32;
                    let ls = |sh: i32| rep32(2 * ((w >> sh) & 7) + 1);
                    let (a0, a1, b0, b1) = (ls(0), ls(3), ls(6), ls(9));
                    let lsv = _mm512_set_epi64(b1, b1, b0, b0, a1, a1, a0, a0);
                    for t in 0..NT {
                        let q8 = q8_pair(&ys[t][bi], k);
                        let s = _mm512_dpbusd_epi32(zero, ones, q8);
                        let p = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero, g, q8), s);
                        acc1[t] = _mm512_add_epi32(acc1[t], _mm512_mullo_epi32(p, lsv));
                        let sd = _mm512_mask_sub_epi32(s, neg, zero, s);
                        acc2[t] = _mm512_add_epi32(acc2[t], _mm512_mullo_epi32(sd, lsv));
                    }
                }
            }
            let dx = scalar::iq1m_scale(&x[48..56]);
            for t in 0..NT {
                let (sumi1, sumi2) = (
                    _mm512_reduce_add_epi32(acc1[t]),
                    _mm512_reduce_add_epi32(acc2[t]),
                );
                sumf[t] += dx * ys[t][bi].d * (sumi1 as f32 + 0.125 * sumi2 as f32);
            }
        }
        out[..NT].copy_from_slice(&sumf[..NT]);
    }
}

// Value k of a GGUF block, for the 15 types of the model: a plain-C++ port of the `val` functions
// of crates/rustico-vulkan/shaders/dequant_*.comp (checked exact against rustico-quant there).
// No SYCL in this file: the SYCL kernels and the host stub call the same code, so the stub
// exercises the decoding logic even where no oneAPI is installed.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace rd {

enum Type { F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q4_0, N_TYPES };

// word offsets into the table buffer (rustico_quant::iq_buffer)
constexpr uint32_t T_KSIGNS = 0, T_IQ2XXS = 32, T_IQ2XS = 544, T_IQ2S = 1568, T_IQ3XXS = 3616, T_IQ3S = 3872, T_IQ1S = 4384;

// bytes and values per block (f32/f16/bf16: a "block" is two values)
constexpr int block_bytes(int t) {
    constexpr int b[N_TYPES] = {8, 4, 4, 34, 144, 176, 210, 136, 66, 74, 82, 98, 110, 50, 56, 18};
    return b[t];
}
constexpr int block_vals(int t) { return (t <= BF16) ? 2 : ((t == Q8_0 || t == Q4_0) ? 32 : 256); }

inline uint32_t u8(const uint8_t* b, int o) { return b[o]; }
inline int i8(const uint8_t* b, int o) { return (int8_t)b[o]; }
inline uint32_t u16(const uint8_t* b, int o) { return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8); }
inline uint32_t u32(const uint8_t* b, int o) { return u16(b, o) | (u16(b, o + 2) << 16); }
inline float bitf(uint32_t u) { return __builtin_bit_cast(float, u); }
inline float half_to_float(uint32_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = (float)m * 5.9604645e-8f;               // subnormal: m * 2^-24
    else if (e == 31) v = bitf(0x7f800000u | (m << 13));     // inf / NaN
    else v = (1.f + (float)m / 1024.f) * (float)(1u << e) / 32768.f;  // 2^(e-15)
    return s ? -v : v;
}
inline float f16(const uint8_t* b, int o) { return half_to_float(u16(b, o)); }

inline uint32_t ksigns(const uint32_t* tab, uint32_t i) { return (tab[T_KSIGNS + (i >> 2)] >> ((i & 3) * 8)) & 255; }
inline uint32_t byteof(uint32_t w, uint32_t j) { return (w >> (8 * j)) & 255; }
inline float grid8(const uint32_t* tab, uint32_t base, uint32_t idx, uint32_t j) { return (float)byteof(tab[base + 2 * idx + (j >> 2)], j & 3); }
inline float grid4(const uint32_t* tab, uint32_t base, uint32_t idx, uint32_t j) { return (float)byteof(tab[base + idx], j); }
inline float sgn(uint32_t bits, uint32_t j) { return ((bits >> j) & 1) ? -1.f : 1.f; }
inline float kv(uint32_t n) {
    constexpr uint32_t KP[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};
    return (float)(int8_t)((KP[n >> 2] >> ((n & 3) * 8)) & 255);
}
// scale and min of sub-block j (get_scale_min_k4) of the 12 bytes at b + o
inline void sm(const uint8_t* b, int o, uint32_t j, float& s, float& m) {
    uint32_t sc, mn;
    if (j < 4) {
        sc = u8(b, o + j) & 63;
        mn = u8(b, o + j + 4) & 63;
    } else {
        sc = (u8(b, o + j + 4) & 15) | ((u8(b, o + j - 4) >> 6) << 4);
        mn = (u8(b, o + j + 4) >> 4) | ((u8(b, o + j) >> 6) << 4);
    }
    s = (float)sc;
    m = (float)mn;
}

// Value k of the block starting at `b`; `tab` is the IQ table buffer (unused by the other types).
template <int T>
inline float val(const uint8_t* b, const uint32_t* tab, uint32_t k);

template <> inline float val<F32>(const uint8_t* b, const uint32_t*, uint32_t k) { return bitf(u32(b, 4 * k)); }
template <> inline float val<F16>(const uint8_t* b, const uint32_t*, uint32_t k) { return f16(b, 2 * k); }
template <> inline float val<BF16>(const uint8_t* b, const uint32_t*, uint32_t k) { return bitf(u16(b, 2 * k) << 16); }
template <> inline float val<Q8_0>(const uint8_t* b, const uint32_t*, uint32_t k) { return f16(b, 0) * (float)i8(b, 2 + k); }
template <> inline float val<Q4_0>(const uint8_t* b, const uint32_t*, uint32_t k) {
    const uint32_t q = u8(b, 2 + (k & 15));
    return f16(b, 0) * (float)((int)(k < 16 ? q & 15 : q >> 4) - 8);
}
template <> inline float val<Q4_K>(const uint8_t* b, const uint32_t*, uint32_t k) {
    const uint32_t c = k >> 6, w = k & 63, l = w & 31, hi = w >> 5;
    const uint32_t qb = u8(b, 16 + 32 * c + l);
    float s, m;
    sm(b, 4, 2 * c + hi, s, m);
    return f16(b, 0) * s * (float)(hi ? qb >> 4 : qb & 15) - f16(b, 2) * m;
}
template <> inline float val<Q5_K>(const uint8_t* b, const uint32_t*, uint32_t k) {
    const uint32_t c = k >> 6, w = k & 63, l = w & 31, hi = w >> 5, j = 2 * c + hi;
    const uint32_t qb = u8(b, 48 + 32 * c + l);
    const uint32_t nib = (hi ? qb >> 4 : qb & 15) + (((u8(b, 16 + l) >> j) & 1) << 4);
    float s, m;
    sm(b, 4, j, s, m);
    return f16(b, 0) * s * (float)nib - f16(b, 2) * m;
}
template <> inline float val<Q6_K>(const uint8_t* b, const uint32_t*, uint32_t k) {
    const uint32_t n = k >> 7, r = k & 127, q4 = r >> 5, l = r & 31;
    const uint32_t qlb = u8(b, 64 * n + l + (q4 & 1) * 32);
    const uint32_t nib = q4 >= 2 ? qlb >> 4 : qlb & 15;
    const uint32_t hb = (u8(b, 128 + 32 * n + l) >> (2 * q4)) & 3;
    const int q = (int)(nib | (hb << 4)) - 32;
    return f16(b, 208) * (float)i8(b, 192 + 8 * n + (l >> 4) + 2 * q4) * (float)q;
}
template <> inline float val<IQ4_XS>(const uint8_t* b, const uint32_t*, uint32_t k) {
    const uint32_t ib = k >> 5, j = k & 31;
    const uint32_t qb = u8(b, 8 + 16 * ib + (j & 15));
    const uint32_t nib = j < 16 ? qb & 15 : qb >> 4;
    const uint32_t ls = ((u8(b, 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15) | (((u16(b, 2) >> (2 * ib)) & 3) << 4);
    return f16(b, 0) * (float)((int)ls - 32) * kv(nib);
}
template <> inline float val<IQ2_XXS>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t aux1 = u32(b, 2 + 8 * ib + 4);
    const float db = f16(b, 0) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    return db * grid8(tab, T_IQ2XXS, u8(b, 2 + 8 * ib + l), j) * sgn(ksigns(tab, (aux1 >> (7 * l)) & 127), j);
}
template <> inline float val<IQ2_XS>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t q = u16(b, 2 + 2 * (4 * ib + l));
    const uint32_t sc = u8(b, 66 + ib);
    const float db = f16(b, 0) * (0.5f + (float)(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    return db * grid8(tab, T_IQ2XS, q & 511, j) * sgn(ksigns(tab, q >> 9), j);
}
template <> inline float val<IQ2_S>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t idx = u8(b, 2 + 4 * ib + l) | ((u8(b, 66 + ib) << (8 - 2 * l)) & 0x300);
    const uint32_t sc = u8(b, 74 + ib);
    const float db = f16(b, 0) * (0.5f + (float)(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    return db * grid8(tab, T_IQ2S, idx, j) * sgn(u8(b, 34 + 4 * ib + l), j);
}
template <> inline float val<IQ3_XXS>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t aux = u32(b, 66 + 4 * ib);
    const float db = f16(b, 0) * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint32_t qi = u8(b, 2 + 8 * ib + 2 * l + (j >> 2));
    return db * grid4(tab, T_IQ3XXS, qi, j & 3) * sgn(ksigns(tab, (aux >> (7 * l)) & 127), j);
}
template <> inline float val<IQ3_S>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t sc = u8(b, 106 + (ib >> 1));
    const float db = f16(b, 0) * (float)(1 + 2 * ((ib & 1) == 0 ? sc & 15 : sc >> 4));
    const uint32_t h = u8(b, 66 + ib);
    const uint32_t idx = u8(b, 2 + 8 * ib + 2 * l + (j >> 2)) | ((h << ((j >> 2) ? 7 - 2 * l : 8 - 2 * l)) & 256);
    return db * grid4(tab, T_IQ3S, idx, j & 3) * sgn(u8(b, 74 + 4 * ib + l), j);
}
template <> inline float val<IQ1_S>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t qh = u16(b, 34 + 2 * ib);
    const float dl = f16(b, 0) * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const uint32_t idx = u8(b, 2 + 4 * ib + l) | (((qh >> (3 * l)) & 7) << 8);
    return dl * ((float)(int8_t)byteof(tab[T_IQ1S + 2 * idx + (j >> 2)], j & 3) + delta);
}
template <> inline float val<IQ1_M>(const uint8_t* b, const uint32_t* tab, uint32_t k) {
    const uint32_t ib = k >> 5, l = (k & 31) >> 3, j = k & 7;
    const uint32_t s0 = u16(b, 48), s1 = u16(b, 50), s2 = u16(b, 52), s3 = u16(b, 54);
    const float d = half_to_float((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
    const uint32_t s = u16(b, 48 + 2 * (ib >> 1));
    const float dl = d * (float)(2 * ((s >> (6 * (ib & 1) + (l < 2 ? 0 : 3))) & 7) + 1);
    const uint32_t h = u8(b, 32 + 2 * ib + (l >> 1));
    const uint32_t idx = u8(b, 4 * ib + l) | ((h << ((l & 1) == 0 ? 8 : 4)) & 0x700);
    const float delta = (h & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;
    return dl * ((float)(int8_t)byteof(tab[T_IQ1S + 2 * idx + (j >> 2)], j & 3) + delta);
}

// The 8 values k0 .. k0+7 of a block (k0 a multiple of 8) at once: the block-level and group-level
// bytes (scales, indices, signs) are read once for the whole group instead of once per value.
template <int T>
inline void val8(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    for (int i = 0; i < 8; i++) o[i] = val<T>(b, tab, k0 + (uint32_t)i);
}
template <> inline void val8<IQ2_XXS>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t aux1 = u32(b, 2 + 8 * ib + 4);
    const float db = f16(b, 0) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    const uint32_t idx = u8(b, 2 + 8 * ib + l), sg = ksigns(tab, (aux1 >> (7 * l)) & 127);
    const uint32_t g0 = tab[T_IQ2XXS + 2 * idx], g1 = tab[T_IQ2XXS + 2 * idx + 1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = db * (float)byteof(g0, j) * sgn(sg, j);
        o[j + 4] = db * (float)byteof(g1, j) * sgn(sg, j + 4);
    }
}
template <> inline void val8<IQ2_XS>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t q = u16(b, 2 + 2 * (4 * ib + l));
    const uint32_t sc = u8(b, 66 + ib);
    const float db = f16(b, 0) * (0.5f + (float)(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    const uint32_t sg = ksigns(tab, q >> 9);
    const uint32_t g0 = tab[T_IQ2XS + 2 * (q & 511)], g1 = tab[T_IQ2XS + 2 * (q & 511) + 1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = db * (float)byteof(g0, j) * sgn(sg, j);
        o[j + 4] = db * (float)byteof(g1, j) * sgn(sg, j + 4);
    }
}
template <> inline void val8<IQ2_S>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t idx = u8(b, 2 + 4 * ib + l) | ((u8(b, 66 + ib) << (8 - 2 * l)) & 0x300);
    const uint32_t sc = u8(b, 74 + ib);
    const float db = f16(b, 0) * (0.5f + (float)(l < 2 ? sc & 15 : sc >> 4)) * 0.25f;
    const uint32_t sg = u8(b, 34 + 4 * ib + l);
    const uint32_t g0 = tab[T_IQ2S + 2 * idx], g1 = tab[T_IQ2S + 2 * idx + 1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = db * (float)byteof(g0, j) * sgn(sg, j);
        o[j + 4] = db * (float)byteof(g1, j) * sgn(sg, j + 4);
    }
}
template <> inline void val8<IQ3_XXS>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t aux = u32(b, 66 + 4 * ib);
    const float db = f16(b, 0) * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint32_t sg = ksigns(tab, (aux >> (7 * l)) & 127);
    const uint32_t g0 = tab[T_IQ3XXS + u8(b, 2 + 8 * ib + 2 * l)], g1 = tab[T_IQ3XXS + u8(b, 2 + 8 * ib + 2 * l + 1)];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = db * (float)byteof(g0, j) * sgn(sg, j);
        o[j + 4] = db * (float)byteof(g1, j) * sgn(sg, j + 4);
    }
}
template <> inline void val8<IQ3_S>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t sc = u8(b, 106 + (ib >> 1));
    const float db = f16(b, 0) * (float)(1 + 2 * ((ib & 1) == 0 ? sc & 15 : sc >> 4));
    const uint32_t h = u8(b, 66 + ib);
    const uint32_t i0 = u8(b, 2 + 8 * ib + 2 * l) | ((h << (8 - 2 * l)) & 256);
    const uint32_t i1 = u8(b, 2 + 8 * ib + 2 * l + 1) | ((h << (7 - 2 * l)) & 256);
    const uint32_t sg = u8(b, 74 + 4 * ib + l);
    const uint32_t g0 = tab[T_IQ3S + i0], g1 = tab[T_IQ3S + i1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = db * (float)byteof(g0, j) * sgn(sg, j);
        o[j + 4] = db * (float)byteof(g1, j) * sgn(sg, j + 4);
    }
}
template <> inline void val8<IQ1_S>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t qh = u16(b, 34 + 2 * ib);
    const float dl = f16(b, 0) * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const uint32_t idx = u8(b, 2 + 4 * ib + l) | (((qh >> (3 * l)) & 7) << 8);
    const uint32_t g0 = tab[T_IQ1S + 2 * idx], g1 = tab[T_IQ1S + 2 * idx + 1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = dl * ((float)(int8_t)byteof(g0, j) + delta);
        o[j + 4] = dl * ((float)(int8_t)byteof(g1, j) + delta);
    }
}
template <> inline void val8<IQ1_M>(const uint8_t* b, const uint32_t* tab, uint32_t k0, float* o) {
    const uint32_t ib = k0 >> 5, l = (k0 & 31) >> 3;
    const uint32_t s0 = u16(b, 48), s1 = u16(b, 50), s2 = u16(b, 52), s3 = u16(b, 54);
    const float d = half_to_float((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
    const uint32_t s = u16(b, 48 + 2 * (ib >> 1));
    const float dl = d * (float)(2 * ((s >> (6 * (ib & 1) + (l < 2 ? 0 : 3))) & 7) + 1);
    const uint32_t h = u8(b, 32 + 2 * ib + (l >> 1));
    const uint32_t idx = u8(b, 4 * ib + l) | ((h << ((l & 1) == 0 ? 8 : 4)) & 0x700);
    const float delta = (h & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;
    const uint32_t g0 = tab[T_IQ1S + 2 * idx], g1 = tab[T_IQ1S + 2 * idx + 1];
    for (uint32_t j = 0; j < 4; j++) {
        o[j] = dl * ((float)(int8_t)byteof(g0, j) + delta);
        o[j + 4] = dl * ((float)(int8_t)byteof(g1, j) + delta);
    }
}

// Partial sum of lane `lane` of `nl` for one row. Blocks of at least `nl` values are shared by all
// lanes (lane l takes the values l*BV/nl ... of every block, so a 256-value block keeps 32 lanes
// busy even on a short row); the two-value float blocks keep the block-per-lane split.
template <int T, int NT>
inline void lane_sum_n(const uint8_t* row, const uint32_t* tab, const float* x, size_t xs, int tn, int nb, int lane, int nl,
                       float* out) {
    size_t xo[NT];
    for (int t = 0; t < NT; t++) xo[t] = (size_t)(t < tn ? t : tn - 1) * xs;
    constexpr int BB = block_bytes(T), BV = block_vals(T);
    float acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    // K-quants and IQ4_XS: lane l takes value l of every 32-value group, so the loads of x and of
    // the quantized bytes are contiguous across the sub-group and the scales are uniform.
    if constexpr (T == Q6_K || T == Q4_K || T == Q5_K || T == IQ4_XS) {
        if (nl == 32) {
            const uint32_t l = (uint32_t)lane;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * BB;
                const float* xb = x + (size_t)b * BV;
                float s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0.f;
                if constexpr (T == Q6_K) {
                    for (uint32_t n = 0; n < 2; n++) {
                        const uint32_t ql0 = u8(blk, 64 * n + l), ql1 = u8(blk, 64 * n + 32 + l), qh = u8(blk, 128 + 32 * n + l);
                        for (uint32_t q4 = 0; q4 < 4; q4++) {
                            const uint32_t qlb = (q4 & 1) ? ql1 : ql0;
                            const uint32_t nib = q4 >= 2 ? qlb >> 4 : qlb & 15;
                            const int q = (int)(nib | (((qh >> (2 * q4)) & 3) << 4)) - 32;
                            {
                                const float e_ = (float)i8(blk, 192 + 8 * n + (l >> 4) + 2 * q4) * (float)q;
                            #pragma unroll
                                for (int t = 0; t < NT; t++) s[t] += e_ * xb[xo[t] + n * 128 + q4 * 32 + l];
                            }
                        }
                    }
                    for (int t = 0; t < NT; t++) s[t] *= f16(blk, 208);
                } else if constexpr (T == Q4_K || T == Q5_K) {
                    const float d = f16(blk, 0), dmin = f16(blk, 2);
                    const uint32_t qoff = T == Q4_K ? 16 : 48;
                    const uint32_t qh = T == Q5_K ? u8(blk, 16 + l) : 0;
                    for (uint32_t c = 0; c < 4; c++) {
                        const uint32_t qb = u8(blk, qoff + 32 * c + l);
                        for (uint32_t hi = 0; hi < 2; hi++) {
                            const uint32_t j = 2 * c + hi;
                            float sc, mn;
                            sm(blk, 4, j, sc, mn);
                            uint32_t nib = hi ? qb >> 4 : qb & 15;
                            if constexpr (T == Q5_K) nib += ((qh >> j) & 1) << 4;
                            {
                                const float e_ = (d * sc * (float)nib - dmin * mn);
                            #pragma unroll
                                for (int t = 0; t < NT; t++) s[t] += e_ * xb[xo[t] + c * 64 + hi * 32 + l];
                            }
                        }
                    }
                } else {
                    const float d = f16(blk, 0);
                    const uint32_t sh = u16(blk, 2);
                    for (uint32_t ib = 0; ib < 8; ib++) {
                        const uint32_t qb = u8(blk, 8 + 16 * ib + (l & 15));
                        const uint32_t nib = l < 16 ? qb & 15 : qb >> 4;
                        const uint32_t ls = ((u8(blk, 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                        {
                            const float e_ = (float)((int)ls - 32) * kv(nib);
                        #pragma unroll
                            for (int t = 0; t < NT; t++) s[t] += e_ * xb[xo[t] + ib * 32 + l];
                        }
                    }
                    for (int t = 0; t < NT; t++) s[t] *= d;
                }
                for (int t = 0; t < NT; t++) acc[t] += s[t];
            }
            for (int t = 0; t < NT; t++) out[t] = acc[t];
            return;
        }
    }
    if (BV >= 32 && nl == 32) {
        constexpr int VPL = BV / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* blk = row + (size_t)b * BB;
            const float* xb = x + (size_t)b * BV + lane * VPL;
            float s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0.f;
#pragma unroll
            for (int i = 0; i < VPL; i++) {
                const float e_ = val<T>(blk, tab, (uint32_t)(lane * VPL + i));
                for (int t = 0; t < NT; t++) s[t] += e_ * xb[xo[t] + i];
            }
            for (int t = 0; t < NT; t++) acc[t] += s[t];
        }
        for (int t = 0; t < NT; t++) out[t] = acc[t];
        return;
    }
    for (int b = lane; b < nb; b += nl) {
        const uint8_t* blk = row + (size_t)b * BB;
        float s[NT];
#pragma unroll
                for (int t = 0; t < NT; t++) s[t] = 0.f;
        for (int k = 0; k < BV; k++) {
            const float e_ = val<T>(blk, tab, (uint32_t)k);
            for (int t = 0; t < NT; t++) s[t] += e_ * x[xo[t] + b * BV + k];
        }
        for (int t = 0; t < NT; t++) acc[t] += s[t];
    }
    for (int t = 0; t < NT; t++) out[t] = acc[t];
    return;
}

template <int T>
inline float lane_sum(const uint8_t* row, const uint32_t* tab, const float* x, int nb, int lane, int nl) {
    constexpr int BB = block_bytes(T), BV = block_vals(T);
    float acc = 0.f;
    // K-quants and IQ4_XS: lane l takes value l of every 32-value group, so the loads of x and of
    // the quantized bytes are contiguous across the sub-group and the scales are uniform.
    if constexpr (T == Q6_K || T == Q4_K || T == Q5_K || T == IQ4_XS) {
        if (nl == 32) {
            const uint32_t l = (uint32_t)lane;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * BB;
                const float* xb = x + (size_t)b * BV;
                float s = 0.f;
                if constexpr (T == Q6_K) {
                    for (uint32_t n = 0; n < 2; n++) {
                        const uint32_t ql0 = u8(blk, 64 * n + l), ql1 = u8(blk, 64 * n + 32 + l), qh = u8(blk, 128 + 32 * n + l);
                        for (uint32_t q4 = 0; q4 < 4; q4++) {
                            const uint32_t qlb = (q4 & 1) ? ql1 : ql0;
                            const uint32_t nib = q4 >= 2 ? qlb >> 4 : qlb & 15;
                            const int q = (int)(nib | (((qh >> (2 * q4)) & 3) << 4)) - 32;
                            s += (float)i8(blk, 192 + 8 * n + (l >> 4) + 2 * q4) * (float)q * xb[n * 128 + q4 * 32 + l];
                        }
                    }
                    s *= f16(blk, 208);
                } else if constexpr (T == Q4_K || T == Q5_K) {
                    const float d = f16(blk, 0), dmin = f16(blk, 2);
                    const uint32_t qoff = T == Q4_K ? 16 : 48;
                    const uint32_t qh = T == Q5_K ? u8(blk, 16 + l) : 0;
                    for (uint32_t c = 0; c < 4; c++) {
                        const uint32_t qb = u8(blk, qoff + 32 * c + l);
                        for (uint32_t hi = 0; hi < 2; hi++) {
                            const uint32_t j = 2 * c + hi;
                            float sc, mn;
                            sm(blk, 4, j, sc, mn);
                            uint32_t nib = hi ? qb >> 4 : qb & 15;
                            if constexpr (T == Q5_K) nib += ((qh >> j) & 1) << 4;
                            s += (d * sc * (float)nib - dmin * mn) * xb[c * 64 + hi * 32 + l];
                        }
                    }
                } else {
                    const float d = f16(blk, 0);
                    const uint32_t sh = u16(blk, 2);
                    for (uint32_t ib = 0; ib < 8; ib++) {
                        const uint32_t qb = u8(blk, 8 + 16 * ib + (l & 15));
                        const uint32_t nib = l < 16 ? qb & 15 : qb >> 4;
                        const uint32_t ls = ((u8(blk, 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                        s += (float)((int)ls - 32) * kv(nib) * xb[ib * 32 + l];
                    }
                    s *= d;
                }
                acc += s;
            }
            return acc;
        }
    }
    if (BV >= 32 && nl == 32) {
        constexpr int VPL = BV / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* blk = row + (size_t)b * BB;
            const float* xb = x + (size_t)b * BV + lane * VPL;
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < VPL; i++) s += val<T>(blk, tab, (uint32_t)(lane * VPL + i)) * xb[i];
            acc += s;
        }
        return acc;
    }
    for (int b = lane; b < nb; b += nl) {
        const uint8_t* blk = row + (size_t)b * BB;
        float s = 0.f;
        for (int k = 0; k < BV; k++) s += val<T>(blk, tab, (uint32_t)k) * x[b * BV + k];
        acc += s;
    }
    return acc;
}


// `NT` tokens at once (x rows `xs` apart, `tn` <= NT of them real): each weight is decoded once.
template <int NT>
inline void lane_sum_nt(int t, const uint8_t* row, const uint32_t* tab, const float* x, size_t xs, int tn, int nb, int lane,
                        int nl, float* out) {
#define RD_CASE(T) case T: lane_sum_n<T, NT>(row, tab, x, xs, tn, nb, lane, nl, out); return;
    switch (t) {
        RD_CASE(F32) RD_CASE(F16) RD_CASE(BF16) RD_CASE(Q8_0) RD_CASE(Q4_K) RD_CASE(Q5_K) RD_CASE(Q6_K)
        RD_CASE(IQ4_XS) RD_CASE(IQ2_XXS) RD_CASE(IQ2_XS) RD_CASE(IQ2_S) RD_CASE(IQ3_XXS) RD_CASE(IQ3_S) RD_CASE(IQ1_S) RD_CASE(Q4_0)
        default: lane_sum_n<IQ1_M, NT>(row, tab, x, xs, tn, nb, lane, nl, out); return;
    }
#undef RD_CASE
}

inline float lane_sum_t(int t, const uint8_t* row, const uint32_t* tab, const float* x, int nb, int lane, int nl) {
    switch (t) {
        case F32: return lane_sum<F32>(row, tab, x, nb, lane, nl);
        case F16: return lane_sum<F16>(row, tab, x, nb, lane, nl);
        case BF16: return lane_sum<BF16>(row, tab, x, nb, lane, nl);
        case Q8_0: return lane_sum<Q8_0>(row, tab, x, nb, lane, nl);
        case Q4_K: return lane_sum<Q4_K>(row, tab, x, nb, lane, nl);
        case Q5_K: return lane_sum<Q5_K>(row, tab, x, nb, lane, nl);
        case Q6_K: return lane_sum<Q6_K>(row, tab, x, nb, lane, nl);
        case IQ4_XS: return lane_sum<IQ4_XS>(row, tab, x, nb, lane, nl);
        case IQ2_XXS: return lane_sum<IQ2_XXS>(row, tab, x, nb, lane, nl);
        case IQ2_XS: return lane_sum<IQ2_XS>(row, tab, x, nb, lane, nl);
        case IQ2_S: return lane_sum<IQ2_S>(row, tab, x, nb, lane, nl);
        case IQ3_XXS: return lane_sum<IQ3_XXS>(row, tab, x, nb, lane, nl);
        case IQ3_S: return lane_sum<IQ3_S>(row, tab, x, nb, lane, nl);
        case IQ1_S: return lane_sum<IQ1_S>(row, tab, x, nb, lane, nl);
        case Q4_0: return lane_sum<Q4_0>(row, tab, x, nb, lane, nl);
        default: return lane_sum<IQ1_M>(row, tab, x, nb, lane, nl);
    }
}

}  // namespace rd

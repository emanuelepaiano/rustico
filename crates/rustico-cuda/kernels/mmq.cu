// Quantized matrix × many vectors with int8 tensor cores (MMQ): the activations are quantized to
// q8_1 (as for mmvq), the weights are decoded tile by tile to int8 values with one f32 scale per
// 16 values (and one offset per 32 for the K-quants with mins) in shared memory, and the products
// run on `mma.sync.m16n8k16.s8` with integer accumulation per 16 values.
//
// Same idea as ggml-cuda `mmq.cuh` (llama.cpp, MIT, commit 5c28615b8): every type is loaded as
// "q8_0 with 16-value scales" and multiplied by one generic kernel. The decoding of each type to
// integers is rustico's (it mirrors `dq32` in quant.cu with the scale factored out): the IQ1
// deltas (±1/8) are folded into the integers by scaling them by 8. Tiles: 16 rows per warp × BN tokens
// (template parameters), 256 columns per shared-memory stage. Needs sm_80+.
#include "common.cuh"
#include "iq_tables.cuh"

typedef unsigned char u8;

#define Q8_1_BYTES 36
// Columns per shared-memory stage and their 32-value sub-blocks.
#ifndef MMQ_KC
#define MMQ_KC 256
#endif
#define MMQ_SPC (MMQ_KC / 32)
// Bytes per row of an int8 tile: the stage + 16 of padding, so the fragment loads of a warp
// (8 rows × 4 words) hit 32 different banks.
#define MMQ_STRIDE (MMQ_KC + 16)

__device__ __forceinline__ unsigned int ld16(const u8 *p) { return p[0] | (p[1] << 8); }
__device__ __forceinline__ unsigned int ld32(const u8 *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned int)p[3] << 24);
}
__device__ __forceinline__ float h2f(unsigned int h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)h));
    return f;
}
__device__ __forceinline__ float half_at(const u8 *p) { return h2f(ld16(p)); }
__device__ __forceinline__ int sgn8(u8 signs, int j, int v) { return signs & kmask_iq2xs[j] ? -v : v; }
__device__ __forceinline__ int grid8(unsigned long long g, int j) { return (u8)(g >> (8 * j)); }
__device__ __forceinline__ int grid4(unsigned int g, int j) { return (u8)(g >> (8 * j)); }

// ggml type ids
#define T_Q4_0 2
#define T_Q8_0 8
#define T_Q4_K 12
#define T_Q5_K 13
#define T_Q6_K 14
#define T_IQ2_XXS 16
#define T_IQ2_XS 17
#define T_IQ3_XXS 18
#define T_IQ1_S 19
#define T_IQ4_NL 20
#define T_IQ3_S 21
#define T_IQ2_S 22
#define T_IQ4_XS 23
#define T_IQ1_M 29

template <int T> struct Traits;
#define TRAITS(T, BS, TS) template <> struct Traits<T> { static constexpr int bs = BS, ts = TS; };
TRAITS(T_Q4_0, 32, 18)
TRAITS(T_Q8_0, 32, 34)
TRAITS(T_IQ4_NL, 32, 18)
TRAITS(T_Q4_K, 256, 144)
TRAITS(T_Q5_K, 256, 176)
TRAITS(T_Q6_K, 256, 210)
TRAITS(T_IQ2_XXS, 256, 66)
TRAITS(T_IQ2_XS, 256, 74)
TRAITS(T_IQ2_S, 256, 82)
TRAITS(T_IQ3_XXS, 256, 98)
TRAITS(T_IQ3_S, 256, 110)
TRAITS(T_IQ1_S, 256, 50)
TRAITS(T_IQ1_M, 256, 56)
TRAITS(T_IQ4_XS, 256, 136)

__device__ __forceinline__ void scale_min_k4(int j, const u8 *q, u8 &sc, u8 &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Sub-block `s` (32 values) of the block at `b` as integers: value j = (j < 16 ? s0 : s1) · q[j]
// − m.
template <int T>
__device__ __forceinline__ void qi32(const u8 *b, int s, int *q, float &s0, float &s1, float &m);

template <> __device__ __forceinline__ void qi32<T_Q4_0>(const u8 *b, int, int *q, float &s0, float &s1, float &m) {
    s0 = s1 = half_at(b);
    m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = (int)(b[2 + j] & 0xf) - 8;
        q[j + 16] = (int)(b[2 + j] >> 4) - 8;
    }
}
template <> __device__ __forceinline__ void qi32<T_Q8_0>(const u8 *b, int, int *q, float &s0, float &s1, float &m) {
    s0 = s1 = half_at(b);
    m = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) q[j] = (signed char)b[2 + j];
}
template <> __device__ __forceinline__ void qi32<T_IQ4_NL>(const u8 *b, int, int *q, float &s0, float &s1, float &m) {
    s0 = s1 = half_at(b);
    m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = kvalues_iq4nl[b[2 + j] & 0xf];
        q[j + 16] = kvalues_iq4nl[b[2 + j] >> 4];
    }
}
template <> __device__ __forceinline__ void qi32<T_Q4_K>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const int n = s / 2, hi = s % 2;
    u8 sc, mn;
    scale_min_k4(2 * n + hi, b + 4, sc, mn);
    s0 = s1 = half_at(b) * sc;
    m = half_at(b + 2) * mn;
    const u8 *qs = b + 16 + 32 * n;
#pragma unroll
    for (int l = 0; l < 32; ++l) q[l] = hi ? qs[l] >> 4 : qs[l] & 0xf;
}
template <> __device__ __forceinline__ void qi32<T_Q5_K>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const int n = s / 2, hi = s % 2;
    u8 sc, mn;
    scale_min_k4(2 * n + hi, b + 4, sc, mn);
    s0 = s1 = half_at(b) * sc;
    m = half_at(b + 2) * mn;
    const u8 *qh = b + 16, *ql = b + 48 + 32 * n;
    const u8 u = 1 << (2 * n + hi);
#pragma unroll
    for (int l = 0; l < 32; ++l) q[l] = (hi ? ql[l] >> 4 : ql[l] & 0xf) + (qh[l] & u ? 16 : 0);
}
template <> __device__ __forceinline__ void qi32<T_Q6_K>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const int n = s / 4, part = s % 4;
    const float d = half_at(b + 208);
    const u8 *ql = b + 64 * n, *qh = b + 128 + 32 * n, *sc = b + 192 + 8 * n;
    s0 = d * (float)(signed char)sc[2 * part];
    s1 = d * (float)(signed char)sc[2 * part + 1];
    m = 0.0f;
    const u8 *lo = ql + 32 * (part & 1);
    const int ls = 4 * (part >> 1), hs = 2 * part;
#pragma unroll
    for (int l = 0; l < 32; ++l) q[l] = (((lo[l] >> ls) & 0xf) | (((qh[l] >> hs) & 3) << 4)) - 32;
}
template <> __device__ __forceinline__ void qi32<T_IQ2_XXS>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const u8 *aux0 = b + 2 + 8 * s;
    const unsigned int aux1 = ld32(b + 2 + 8 * s + 4);
    s0 = s1 = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    m = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned long long g = iq2xxs_grid[aux0[l]];
        const u8 signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sgn8(signs, j, grid8(g, j));
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ2_XS>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const u8 sc = b[66 + s];
    s0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    m = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int v = ld16(b + 2 + 2 * (4 * s + l));
        const unsigned long long g = iq2xs_grid[v & 511];
        const u8 signs = ksigns_iq2xs[v >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sgn8(signs, j, grid8(g, j));
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ2_S>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const u8 *qs = b + 2, *signs = b + 34, *qh = b + 66, sc = b[74 + s];
    s0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    m = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = qs[4 * s + l] | (((unsigned int)qh[s] << (8 - 2 * l)) & 0x300);
        const unsigned long long g = iq2s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sgn8(signs[4 * s + l], j, grid8(g, j));
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ3_XXS>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const unsigned int aux = ld32(b + 66 + 4 * s);
    s0 = s1 = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    m = 0.0f;
    const u8 *qs = b + 2 + 8 * s;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const u8 signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const unsigned int g1 = iq3xxs_grid[qs[2 * l]], g2 = iq3xxs_grid[qs[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = sgn8(signs, j, grid4(g1, j));
            q[8 * l + j + 4] = sgn8(signs, j + 4, grid4(g2, j));
        }
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ3_S>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const u8 *qs = b + 2 + 8 * s, *signs = b + 74;
    const u8 sc = b[106 + s / 2];
    s0 = s1 = d * (float)(1 + 2 * (s % 2 == 0 ? sc & 0xf : sc >> 4));
    m = 0.0f;
    const unsigned int h = b[66 + s];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int g1 = iq3s_grid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)];
        const unsigned int g2 = iq3s_grid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
        const u8 sg = signs[4 * s + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = sgn8(sg, j, grid4(g1, j));
            q[8 * l + j + 4] = sgn8(sg, j + 4, grid4(g2, j));
        }
    }
}
// IQ1: value = dl · (grid + δ) with δ = ±1/8 → dl/8 · (8 · grid ± 1).
template <> __device__ __forceinline__ void qi32<T_IQ1_S>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const unsigned int qh = ld16(b + 34 + 2 * s);
    s0 = s1 = d * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    m = 0.0f;
    const int delta = qh & 0x8000 ? -1 : 1;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = b[2 + 4 * s + l] | (((qh >> (3 * l)) & 7) << 8);
        const unsigned long long g = iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * (int)(signed char)(g >> (8 * j)) + delta;
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ1_M>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const u8 *qs = b + 4 * s, *qh = b + 32 + 2 * s;
    const unsigned int sc0 = ld16(b + 48), sc1 = ld16(b + 50), sc2 = ld16(b + 52), sc3 = ld16(b + 54);
    const unsigned int scale =
        (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    const float d = h2f(scale);
    const unsigned int sv = ld16(b + 48 + 2 * (s / 2));
    s0 = d * (float)(2 * ((sv >> (6 * (s % 2))) & 7) + 1) * 0.125f;
    s1 = d * (float)(2 * ((sv >> (6 * (s % 2) + 3)) & 7) + 1) * 0.125f;
    m = 0.0f;
    const unsigned int idx[4] = {
        qs[0] | (((unsigned int)qh[0] << 8) & 0x700),
        qs[1] | (((unsigned int)qh[0] << 4) & 0x700),
        qs[2] | (((unsigned int)qh[1] << 8) & 0x700),
        qs[3] | (((unsigned int)qh[1] << 4) & 0x700),
    };
    const int delta[4] = {
        qh[0] & 0x08 ? -1 : 1,
        qh[0] & 0x80 ? -1 : 1,
        qh[1] & 0x08 ? -1 : 1,
        qh[1] & 0x80 ? -1 : 1,
    };
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned long long g = iq1s_grid[idx[l]];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * (int)(signed char)(g >> (8 * j)) + delta[l];
    }
}
template <> __device__ __forceinline__ void qi32<T_IQ4_XS>(const u8 *b, int s, int *q, float &s0, float &s1, float &m) {
    const float d = half_at(b);
    const unsigned int sh = ld16(b + 2);
    const unsigned int ls = ((b[4 + s / 2] >> (4 * (s % 2))) & 0xf) | (((sh >> (2 * s)) & 3) << 4);
    s0 = s1 = d * (float)((int)ls - 32);
    m = 0.0f;
    const u8 *qs = b + 8 + 16 * s;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j] = kvalues_iq4nl[qs[j] & 0xf];
        q[j + 16] = kvalues_iq4nl[qs[j] >> 4];
    }
}

__device__ __forceinline__ int pack4(const int *q) {
    return (q[0] & 0xff) | ((q[1] & 0xff) << 8) | ((q[2] & 0xff) << 16) | ((unsigned int)q[3] << 24);
}

// c = a · b (16 × 16 int8 by 16 × 8 int8, int32 result).
__device__ __forceinline__ void mma_s8(int *c, int a0, int a1, int b) {
#if __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
        "{%7, %7, %7, %7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(z));
#else
    __trap();
#endif
}

// The tile state of one block: int8 values and scales of BM weight rows and BN tokens for one
// stage of columns.
template <int BM, int BN> struct MmqSmem {
    u8 wq[BM * MMQ_STRIDE];
    u8 xq[BN * MMQ_STRIDE];
    float ws[BM][2 * MMQ_SPC + 1];  // scale per 16 values (+1 padding)
    float wm[BM][MMQ_SPC + 1];      // offset per 32 values (K-quants with mins)
    float xd[BN][MMQ_SPC + 1];      // q8_1 scale per 32 values
    float xs[BN][MMQ_SPC + 1];      // d · Σ q of the q8_1 block, per 32 values
};

// Decodes weight rows [r0, r0 + BM) (clamped to `rows`) for the columns of stage kc.
template <int T, int BM, int BN, int NT>
__device__ __forceinline__ void mmq_load_w(MmqSmem<BM, BN> &sm, const u8 *w, unsigned int rows,
                                           unsigned int row_bytes, unsigned int r0,
                                           unsigned int kc) {
    constexpr int bs = Traits<T>::bs, ts = Traits<T>::ts, spb = bs / 32;
    for (int task = threadIdx.x; task < BM * MMQ_SPC; task += NT) {
        const int r = task / MMQ_SPC, s = task % MMQ_SPC;
        const unsigned int row = min(r0 + r, rows - 1);
        const unsigned int sbg = kc * MMQ_SPC + s;
        const u8 *b = w + (unsigned long long)row * row_bytes + (unsigned long long)(sbg / spb) * ts;
        int q[32];
        float s0, s1, m;
        qi32<T>(b, sbg % spb, q, s0, s1, m);
        int *dst = (int *)(sm.wq + r * MMQ_STRIDE + s * 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = pack4(q + 4 * j);
        sm.ws[r][2 * s] = s0;
        sm.ws[r][2 * s + 1] = s1;
        sm.wm[r][s] = m;
    }
}

// Copies the q8_1 blocks of tokens [t0, t0 + BN) (rows of `xq` given by `tok`, or t itself) for
// the columns of stage kc; tokens past `n` are zero.
template <int BM, int BN, int NT>
__device__ __forceinline__ void mmq_load_x(MmqSmem<BM, BN> &sm, const u8 *xq, unsigned int cols,
                                           unsigned int n, unsigned int t0, unsigned int kc,
                                           const unsigned int *tok) {
    const unsigned int bpr = cols / 32;
    for (int task = threadIdx.x; task < BN * MMQ_SPC; task += NT) {
        const int t = task / MMQ_SPC, s = task % MMQ_SPC;
        int *dst = (int *)(sm.xq + t * MMQ_STRIDE + s * 32);
        if (t0 + t < n) {
            const unsigned int src = tok ? tok[t0 + t] : t0 + t;
            const u8 *blk = xq + ((unsigned long long)src * bpr + kc * MMQ_SPC + s) * Q8_1_BYTES;
            const int *qs = (const int *)(blk + 4);
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = qs[j];
                sum = __dp4a(qs[j], 0x01010101, sum);
            }
            // The sum of the int8 values, not the f16 one of the block (rounded to 11 bits).
            const float d = half_at(blk);
            sm.xd[t][s] = d;
            sm.xs[t][s] = d * (float)sum;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = 0;
            sm.xd[t][s] = 0.0f;
            sm.xs[t][s] = 0.0f;
        }
    }
}

// acc (BN/8 n-tiles × 4) += the products of the staged columns: warp `wp` owns rows
// [16 wp, 16 wp + 16) of the tile.
template <bool S16, bool HM, int BM, int BN>
__device__ __forceinline__ void mmq_compute(const MmqSmem<BM, BN> &sm, float (*acc)[4]) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int ra = 16 * wp + g, rb = ra + 8;
#pragma unroll 2
    for (int s = 0; s < MMQ_SPC; ++s) {
        const int k0 = s * 32 + 4 * t;
        const int a0l = *(const int *)(sm.wq + ra * MMQ_STRIDE + k0);
        const int a1l = *(const int *)(sm.wq + rb * MMQ_STRIDE + k0);
        const int a0h = *(const int *)(sm.wq + ra * MMQ_STRIDE + k0 + 16);
        const int a1h = *(const int *)(sm.wq + rb * MMQ_STRIDE + k0 + 16);
        const float sal = sm.ws[ra][2 * s], sbl = sm.ws[rb][2 * s];
        const float sah = S16 ? sm.ws[ra][2 * s + 1] : sal, sbh = S16 ? sm.ws[rb][2 * s + 1] : sbl;
        const float ma = HM ? sm.wm[ra][s] : 0.0f, mb = HM ? sm.wm[rb][s] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
            const int tk = nt * 8 + g;
            const int bl = *(const int *)(sm.xq + tk * MMQ_STRIDE + k0);
            const int bh = *(const int *)(sm.xq + tk * MMQ_STRIDE + k0 + 16);
            int cl[4], ch[4];
            mma_s8(cl, a0l, a1l, bl);
            mma_s8(ch, a0h, a1h, bh);
            const int c0 = nt * 8 + 2 * t;
            const float d0 = sm.xd[c0][s], d1 = sm.xd[c0 + 1][s];
            float v[4];
            if (S16) {
                v[0] = ((float)cl[0] * sal + (float)ch[0] * sah) * d0;
                v[1] = ((float)cl[1] * sal + (float)ch[1] * sah) * d1;
                v[2] = ((float)cl[2] * sbl + (float)ch[2] * sbh) * d0;
                v[3] = ((float)cl[3] * sbl + (float)ch[3] * sbh) * d1;
            } else {
                v[0] = (float)(cl[0] + ch[0]) * sal * d0;
                v[1] = (float)(cl[1] + ch[1]) * sal * d1;
                v[2] = (float)(cl[2] + ch[2]) * sbl * d0;
                v[3] = (float)(cl[3] + ch[3]) * sbl * d1;
            }
            if (HM) {
                const float y0 = sm.xs[c0][s], y1 = sm.xs[c0 + 1][s];
                v[0] -= ma * y0;
                v[1] -= ma * y1;
                v[2] -= mb * y0;
                v[3] -= mb * y1;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] += v[i];
        }
    }
}

// y[o(t)][r] = W[r] · x[tok(t)]: block (bx, by) computes rows [BM bx, BM bx + BM) × tokens
// [BN by, BN by + BN). `xq`: q8_1 rows of cols/32 blocks. cols % 256 == 0.
template <int T, bool S16, bool HM, int WARPS, int BN>
__device__ void mmq_impl(float *y, const u8 *w, const u8 *xq, unsigned int rows, unsigned int cols,
                         unsigned int row_bytes, unsigned int n, unsigned int ldy,
                         const unsigned int *tok, const unsigned int *out_row) {
    constexpr int BM = 16 * WARPS, NT = 32 * WARPS;
    extern __shared__ __align__(16) u8 smem_raw[];
    MmqSmem<BM, BN> &sm = *(MmqSmem<BM, BN> *)smem_raw;
    const unsigned int r0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    float acc[BN / 8][4];
#pragma unroll
    for (int i = 0; i < BN / 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    for (unsigned int kc = 0; kc < cols / MMQ_KC; ++kc) {
        mmq_load_w<T, BM, BN, NT>(sm, w, rows, row_bytes, r0, kc);
        mmq_load_x<BM, BN, NT>(sm, xq, cols, n, t0, kc, tok);
        __syncthreads();
        mmq_compute<S16, HM, BM, BN>(sm, acc);
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int r = r0 + 16 * wp + g + (i >= 2 ? 8 : 0);
            const unsigned int tk = t0 + nt * 8 + 2 * t + (i & 1);
            if (r < rows && tk < n) {
                const unsigned int o = out_row ? out_row[tk] : tk;
                y[(unsigned long long)o * ldy + r] = acc[nt][i];
            }
        }
    }
}

// Grouped experts: z = blockIdx.z is a (matrix, token range) pair: tokens [off[z], off[z+1]) of
// the token list `tok` (rows of xq) use the matrix at wptr[z] and write rows out_row[...] of y.
template <int T, bool S16, bool HM, int WARPS, int BN>
__device__ void mmq_grouped_impl(float *y, const unsigned long long *wptr, const u8 *xq,
                                 const unsigned int *off, const unsigned int *tok,
                                 const unsigned int *out_row, unsigned int rows, unsigned int cols,
                                 unsigned int row_bytes, unsigned int ldy) {
    const unsigned int z = blockIdx.z, a = off[z], e = off[z + 1];
    if (a + blockIdx.y * BN >= e) return;  // fewer tokens than this tile: whole block leaves
    mmq_impl<T, S16, HM, WARPS, BN>(y, (const u8 *)wptr[z], xq, rows, cols, row_bytes, e - a, ldy,
                                    tok + a, out_row + a);
}

#define MMQ_CFG(NAME, T, S16, HM, W, BN)                                                        \
    extern "C" __global__ void __launch_bounds__(W * 32) mmq_##NAME##_##W##_##BN(                 \
        float *y, const u8 *w, const u8 *xq, unsigned int rows, unsigned int cols,                \
        unsigned int row_bytes, unsigned int n) {                                                 \
        mmq_impl<T, S16, HM, W, BN>(y, w, xq, rows, cols, row_bytes, n, rows, nullptr, nullptr);  \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(W * 32) mmq_grouped_##NAME##_##W##_##BN(         \
        float *y, const unsigned long long *wptr, const u8 *xq, const unsigned int *off,          \
        const unsigned int *tok, const unsigned int *out_row, unsigned int rows,                  \
        unsigned int cols, unsigned int row_bytes, unsigned int ldy) {                            \
        mmq_grouped_impl<T, S16, HM, W, BN>(y, wptr, xq, off, tok, out_row, rows, cols,           \
                                            row_bytes, ldy);                                      \
    }
// Two tile shapes: 64 × 64 (4 warps, ~45 KiB: two blocks per SM) for few tokens or small
// matrices, 128 × 128 (8 warps, ~83 KiB) for large products (half the decoding per product).
#define MMQ(NAME, T, S16, HM)                                                                   \
    MMQ_CFG(NAME, T, S16, HM, 4, 64)                                                              \
    MMQ_CFG(NAME, T, S16, HM, 8, 128)

MMQ(q4_0, T_Q4_0, false, false)
MMQ(q8_0, T_Q8_0, false, false)
MMQ(iq4_nl, T_IQ4_NL, false, false)
MMQ(q4_k, T_Q4_K, false, true)
MMQ(q5_k, T_Q5_K, false, true)
MMQ(q6_k, T_Q6_K, true, false)
MMQ(iq2_xxs, T_IQ2_XXS, false, false)
MMQ(iq2_xs, T_IQ2_XS, true, false)
MMQ(iq2_s, T_IQ2_S, true, false)
MMQ(iq3_xxs, T_IQ3_XXS, false, false)
MMQ(iq3_s, T_IQ3_S, false, false)
MMQ(iq1_s, T_IQ1_S, false, false)
MMQ(iq1_m, T_IQ1_M, true, false)
MMQ(iq4_xs, T_IQ4_XS, false, false)

// Quantized weights: dequantization of 32-value sub-blocks and the matrix-vector product.
//
// Block layouts and arithmetic follow ggml's dequantize_row_* (llama.cpp
// `ggml/src/ggml-quants.c`, MIT, commit 5c28615b8) as ported in rustico-quant, so the values
// match the CPU reference up to FMA contraction. Blocks are read byte by byte: their sizes
// (18, 34, 98, 110, 144, … bytes) leave multi-byte fields unaligned.
//
// The matvec dequantizes to f32 and multiplies by the f32 activations (no q8_1 quantization of
// the activations as ggml's mmvq does): numerically it is the reference's product.
#include "common.cuh"
#include "iq_tables.cuh"

typedef unsigned char u8;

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
__device__ __forceinline__ float sgn(u8 signs, int j) { return signs & kmask_iq2xs[j] ? -1.0f : 1.0f; }
__device__ __forceinline__ u8 grid8(unsigned long long g, int j) { return (u8)(g >> (8 * j)); }
__device__ __forceinline__ u8 grid4(unsigned int g, int j) { return (u8)(g >> (8 * j)); }

// ggml type ids
#define T_F32 0
#define T_F16 1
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
#define T_BF16 30

// (values per block, bytes per block)
template <int T> struct Traits;
#define TRAITS(T, BS, TS) template <> struct Traits<T> { static constexpr int bs = BS, ts = TS; };
TRAITS(T_F32, 1, 4)
TRAITS(T_F16, 1, 2)
TRAITS(T_BF16, 1, 2)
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

// The 32 values of sub-block `s` of the block at `b` (s < bs / 32; 0 for 32-value blocks).
// For the 1-value types `b` points at the first of the 32 elements.
template <int T> __device__ __forceinline__ void dq32(const u8 *b, int s, float *y);

// The 1-value types read their 32 values with 16-byte loads when the row chunk is 16-byte
// aligned (whole matrices are: pool buffers and GGUF offsets are), else value by value. The
// values, and so every product made of them, are the same either way.
__device__ __forceinline__ bool aligned16(const u8 *b) {
    return ((unsigned long long)b & 15) == 0;
}
template <> __device__ __forceinline__ void dq32<T_F32>(const u8 *b, int, float *y) {
    if (aligned16(b)) {
        const float4 *f4 = (const float4 *)b;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 v = __ldg(f4 + j);
            y[4 * j] = v.x;
            y[4 * j + 1] = v.y;
            y[4 * j + 2] = v.z;
            y[4 * j + 3] = v.w;
        }
        return;
    }
    const float *f = (const float *)b;  // f32 rows are 4-byte aligned
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = f[j];
}
// Eight 16-bit values of a 16-byte word, low half first.
__device__ __forceinline__ void halves8(const uint4 v, unsigned int *h) {
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[2 * i] = w[i] & 0xffff;
        h[2 * i + 1] = w[i] >> 16;
    }
}
template <> __device__ __forceinline__ void dq32<T_F16>(const u8 *b, int, float *y) {
    if (aligned16(b)) {
        const uint4 *q = (const uint4 *)b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int h[8];
            halves8(__ldg(q + j), h);
#pragma unroll
            for (int i = 0; i < 8; ++i) y[8 * j + i] = h2f(h[i]);
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = half_at(b + 2 * j);
}
template <> __device__ __forceinline__ void dq32<T_BF16>(const u8 *b, int, float *y) {
    if (aligned16(b)) {
        const uint4 *q = (const uint4 *)b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int h[8];
            halves8(__ldg(q + j), h);
#pragma unroll
            for (int i = 0; i < 8; ++i) y[8 * j + i] = __uint_as_float(h[i] << 16);
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = __uint_as_float(ld16(b + 2 * j) << 16);
}
template <> __device__ __forceinline__ void dq32<T_Q4_0>(const u8 *b, int, float *y) {
    const float d = half_at(b);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        y[j] = (float)((int)(b[2 + j] & 0xf) - 8) * d;
        y[j + 16] = (float)((int)(b[2 + j] >> 4) - 8) * d;
    }
}
template <> __device__ __forceinline__ void dq32<T_Q8_0>(const u8 *b, int, float *y) {
    const float d = half_at(b);
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = (float)(signed char)b[2 + j] * d;
}
template <> __device__ __forceinline__ void dq32<T_IQ4_NL>(const u8 *b, int, float *y) {
    const float d = half_at(b);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)kvalues_iq4nl[b[2 + j] & 0xf];
        y[j + 16] = d * (float)kvalues_iq4nl[b[2 + j] >> 4];
    }
}
template <> __device__ __forceinline__ void dq32<T_Q4_K>(const u8 *b, int s, float *y) {
    const int n = s / 2, hi = s % 2;
    u8 sc, m;
    scale_min_k4(2 * n + hi, b + 4, sc, m);
    const float d1 = half_at(b) * sc, m1 = half_at(b + 2) * m;
    const u8 *q = b + 16 + 32 * n;
    #pragma unroll
    for (int l = 0; l < 32; ++l) y[l] = d1 * (float)(hi ? q[l] >> 4 : q[l] & 0xf) - m1;
}
template <> __device__ __forceinline__ void dq32<T_Q5_K>(const u8 *b, int s, float *y) {
    const int n = s / 2, hi = s % 2;
    u8 sc, m;
    scale_min_k4(2 * n + hi, b + 4, sc, m);
    const float d1 = half_at(b) * sc, m1 = half_at(b + 2) * m;
    const u8 *qh = b + 16, *ql = b + 48 + 32 * n;
    const u8 u = 1 << (2 * n + hi);
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int q = (hi ? ql[l] >> 4 : ql[l] & 0xf) + (qh[l] & u ? 16 : 0);
        y[l] = d1 * (float)q - m1;
    }
}
template <> __device__ __forceinline__ void dq32<T_Q6_K>(const u8 *b, int s, float *y) {
    const int n = s / 4, part = s % 4;
    const float d = half_at(b + 208);
    const u8 *ql = b + 64 * n, *qh = b + 128 + 32 * n, *sc = b + 192 + 8 * n;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        int q;
        switch (part) {
            case 0: q = (ql[l] & 0xf) | ((qh[l] & 3) << 4); break;
            case 1: q = (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4); break;
            case 2: q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4); break;
            default: q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4); break;
        }
        y[l] = d * (float)(signed char)sc[l / 16 + 2 * part] * (float)(q - 32);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ2_XXS>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const u8 *aux0 = b + 2 + 8 * s;
    const unsigned int aux1 = ld32(b + 2 + 8 * s + 4);
    const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned long long g = iq2xxs_grid[aux0[l]];
        const u8 signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db * (float)grid8(g, j) * sgn(signs, j);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ2_XS>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const u8 sc = b[66 + s];
    const float db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int q = ld16(b + 2 + 2 * (4 * s + l));
        const unsigned long long g = iq2xs_grid[q & 511];
        const u8 signs = ksigns_iq2xs[q >> 9];
        const float dl = l < 2 ? db0 : db1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (float)grid8(g, j) * sgn(signs, j);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ2_S>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const u8 *qs = b + 2, *signs = b + 34, *qh = b + 66, sc = b[74 + s];
    const float db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = qs[4 * s + l] | (((unsigned int)qh[s] << (8 - 2 * l)) & 0x300);
        const unsigned long long g = iq2s_grid[idx];
        const float dl = l < 2 ? db0 : db1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (float)grid8(g, j) * sgn(signs[4 * s + l], j);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ3_XXS>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const unsigned int aux = ld32(b + 66 + 4 * s);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const u8 *qs = b + 2 + 8 * s;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const u8 signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const unsigned int g1 = iq3xxs_grid[qs[2 * l]], g2 = iq3xxs_grid[qs[2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * (float)grid4(g1, j) * sgn(signs, j);
            y[8 * l + j + 4] = db * (float)grid4(g2, j) * sgn(signs, j + 4);
        }
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ3_S>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const u8 *qs = b + 2 + 8 * s, *signs = b + 74;
    const u8 sc = b[106 + s / 2];
    const float db = d * (float)(1 + 2 * (s % 2 == 0 ? sc & 0xf : sc >> 4));
    const unsigned int h = b[66 + s];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int g1 = iq3s_grid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)];
        const unsigned int g2 = iq3s_grid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
        const u8 sg = signs[4 * s + l];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * (float)grid4(g1, j) * sgn(sg, j);
            y[8 * l + j + 4] = db * (float)grid4(g2, j) * sgn(sg, j + 4);
        }
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ1_S>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const unsigned int qh = ld16(b + 34 + 2 * s);
    const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -0.125f : 0.125f;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = b[2 + 4 * s + l] | (((qh >> (3 * l)) & 7) << 8);
        const unsigned long long g = iq1s_grid[idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * ((float)(signed char)grid8(g, j) + delta);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ1_M>(const u8 *b, int s, float *y) {
    const u8 *qs = b + 4 * s, *qh = b + 32 + 2 * s;
    const unsigned int sc0 = ld16(b + 48), sc1 = ld16(b + 50), sc2 = ld16(b + 52), sc3 = ld16(b + 54);
    const unsigned int scale =
        (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    const float d = h2f(scale);
    const unsigned int sv = ld16(b + 48 + 2 * (s / 2));
    const float dl1 = d * (float)(2 * ((sv >> (6 * (s % 2))) & 7) + 1);
    const float dl2 = d * (float)(2 * ((sv >> (6 * (s % 2) + 3)) & 7) + 1);
    const unsigned int idx[4] = {
        qs[0] | (((unsigned int)qh[0] << 8) & 0x700),
        qs[1] | (((unsigned int)qh[0] << 4) & 0x700),
        qs[2] | (((unsigned int)qh[1] << 8) & 0x700),
        qs[3] | (((unsigned int)qh[1] << 4) & 0x700),
    };
    const float delta[4] = {
        qh[0] & 0x08 ? -0.125f : 0.125f,
        qh[0] & 0x80 ? -0.125f : 0.125f,
        qh[1] & 0x08 ? -0.125f : 0.125f,
        qh[1] & 0x80 ? -0.125f : 0.125f,
    };
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned long long g = iq1s_grid[idx[l]];
        const float sc = l < 2 ? dl1 : dl2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = sc * ((float)(signed char)grid8(g, j) + delta[l]);
    }
}
template <> __device__ __forceinline__ void dq32<T_IQ4_XS>(const u8 *b, int s, float *y) {
    const float d = half_at(b);
    const unsigned int sh = ld16(b + 2);
    const unsigned int ls = ((b[4 + s / 2] >> (4 * (s % 2))) & 0xf) | (((sh >> (2 * s)) & 3) << 4);
    const float dl = d * (float)((int)ls - 32);
    const u8 *qs = b + 8 + 16 * s;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        y[j] = dl * (float)kvalues_iq4nl[qs[j] & 0xf];
        y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
    }
}

// Sub-block `sb` (32 values) of a row starting at `row`.
template <int T> __device__ __forceinline__ void row_dq32(const u8 *row, unsigned int sb, float *y) {
    constexpr int bs = Traits<T>::bs, ts = Traits<T>::ts;
    if constexpr (bs == 1) {
        dq32<T>(row + (unsigned long long)sb * 32 * ts, 0, y);
    } else {
        constexpr int spb = bs / 32;
        dq32<T>(row + (unsigned long long)(sb / spb) * ts, sb % spb, y);
    }
}

// out[r][c] = W[r][c] as f32 for rows [0, rows): one thread per 32-value sub-block.
template <int T>
__device__ void dequant_impl(float *out, const u8 *w, unsigned int rows, unsigned int cols,
                             unsigned int row_bytes) {
    const unsigned int spr = cols / 32;
    const unsigned long long total = (unsigned long long)rows * spr;
    RUSTICO_FOR_EACH(i, total) {
        const unsigned int r = i / spr, sb = i % spr;
        float v[32];
        row_dq32<T>(w + (unsigned long long)r * row_bytes, sb, v);
        float *o = out + (unsigned long long)r * cols + sb * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[j] = v[j];
    }
}

// out[t] = W[ids[t]] as f32 for t < n (embedding lookup): one thread per 32-value sub-block.
template <int T>
__device__ void gather_impl(float *out, const u8 *w, const unsigned int *ids, unsigned int n,
                            unsigned int cols, unsigned int row_bytes) {
    const unsigned int spr = cols / 32;
    const unsigned long long total = (unsigned long long)n * spr;
    RUSTICO_FOR_EACH(i, total) {
        const unsigned int t = i / spr, sb = i % spr;
        float v[32];
        row_dq32<T>(w + (unsigned long long)ids[t] * row_bytes, sb, v);
        float *o = out + (unsigned long long)t * cols + sb * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[j] = v[j];
    }
}

#define MV_MAX_COLS 8
#define MV_WARPS 8

// y[t][r] = W[r] · x[t] for the `nt` tokens of this block's chunk (blockIdx.y; nt ≤ 8, chosen by
// the host so the chunk fits in shared memory). The chunk of x is staged in shared memory with one
// float of padding every 32, so lane `l` reading element j of its sub-block hits bank (l + j) % 32:
// no conflicts. Blocks of 8 warps; each warp handles `rpw` consecutive rows, and in each row lane
// `l` dequantizes sub-blocks l, l + 32, … once for all the tokens.
template <int T>
__device__ void matvec_impl(float *y, const u8 *w, const float *x, unsigned int rows,
                            unsigned int cols, unsigned int row_bytes, unsigned int n,
                            unsigned int tpb, unsigned int rpw) {
    extern __shared__ float xs[];
    const unsigned int spr = cols / 32, stride = spr * 33;
    const unsigned int t0 = blockIdx.y * tpb;
    const unsigned int nt = min(tpb, n - t0);
    const unsigned int tid = threadIdx.y * 32 + threadIdx.x;
    for (unsigned int i = tid; i < nt * cols; i += 32 * MV_WARPS) {
        const unsigned int t = i / cols, c = i % cols;
        xs[t * stride + (c / 32) * 33 + c % 32] = x[(unsigned long long)(t0 + t) * cols + c];
    }
    __syncthreads();
    const unsigned int r0 = (blockIdx.x * MV_WARPS + threadIdx.y) * rpw;
    for (unsigned int row = r0; row < min(r0 + rpw, rows); ++row) {
        const u8 *wr = w + (unsigned long long)row * row_bytes;
        float acc[MV_MAX_COLS];
#pragma unroll
        for (int t = 0; t < MV_MAX_COLS; ++t) acc[t] = 0.0f;
        for (unsigned int sb = threadIdx.x; sb < spr; sb += 32) {
            float v[32];
            row_dq32<T>(wr, sb, v);
#pragma unroll
            for (int t = 0; t < MV_MAX_COLS; ++t) {
                if (t < nt) {
                    const float *xv = xs + t * stride + sb * 33;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(v[j], xv[j], s);
                    acc[t] += s;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MV_MAX_COLS; ++t) {
            const float s = warp_sum(acc[t]);
            if (threadIdx.x == 0 && t < nt) y[(unsigned long long)(t0 + t) * rows + row] = s;
        }
    }
}

#define QUANT_KERNELS(NAME, T)                                                                  \
    extern "C" __global__ void dequant_##NAME(float *out, const u8 *w, unsigned int rows,         \
                                              unsigned int cols, unsigned int row_bytes) {        \
        dequant_impl<T>(out, w, rows, cols, row_bytes);                                           \
    }                                                                                             \
    extern "C" __global__ void gather_##NAME(float *out, const u8 *w, const unsigned int *ids,   \
                                             unsigned int n, unsigned int cols,                   \
                                             unsigned int row_bytes) {                            \
        gather_impl<T>(out, w, ids, n, cols, row_bytes);                                          \
    }                                                                                             \
    extern "C" __global__ void matvec_##NAME(float *y, const u8 *w, const float *x,              \
                                             unsigned int rows, unsigned int cols,                \
                                             unsigned int row_bytes, unsigned int n,              \
                                             unsigned int tpb, unsigned int rpw) {                \
        matvec_impl<T>(y, w, x, rows, cols, row_bytes, n, tpb, rpw);                              \
    }

QUANT_KERNELS(f32, T_F32)
QUANT_KERNELS(f16, T_F16)
QUANT_KERNELS(bf16, T_BF16)
QUANT_KERNELS(q4_0, T_Q4_0)
QUANT_KERNELS(q8_0, T_Q8_0)
QUANT_KERNELS(iq4_nl, T_IQ4_NL)
QUANT_KERNELS(q4_k, T_Q4_K)
QUANT_KERNELS(q5_k, T_Q5_K)
QUANT_KERNELS(q6_k, T_Q6_K)
QUANT_KERNELS(iq2_xxs, T_IQ2_XXS)
QUANT_KERNELS(iq2_xs, T_IQ2_XS)
QUANT_KERNELS(iq2_s, T_IQ2_S)
QUANT_KERNELS(iq3_xxs, T_IQ3_XXS)
QUANT_KERNELS(iq3_s, T_IQ3_S)
QUANT_KERNELS(iq1_s, T_IQ1_S)
QUANT_KERNELS(iq1_m, T_IQ1_M)
QUANT_KERNELS(iq4_xs, T_IQ4_XS)

// Coalesced warp-per-row matvec for 1-value types (F32, BF16, F16, K4.1): each warp reads 128
// contiguous elements per iteration (`float4` / `uint2` per lane = 100% coalesced global loads),
// reusing every weight across up to 8 tokens (`x` read through L1 cache).
template <int T> __device__ __forceinline__ void ld4_dense(const u8 *wr, unsigned int c, float &w0,
                                                           float &w1, float &w2, float &w3);

template <> __device__ __forceinline__ void ld4_dense<T_F32>(const u8 *wr, unsigned int c,
                                                             float &w0, float &w1, float &w2,
                                                             float &w3) {
    const float *p = (const float *)wr + c;
    if (((unsigned long long)p & 15) == 0) {
        const float4 v = __ldg((const float4 *)p);
        w0 = v.x;
        w1 = v.y;
        w2 = v.z;
        w3 = v.w;
    } else {
        w0 = __ldg(p);
        w1 = __ldg(p + 1);
        w2 = __ldg(p + 2);
        w3 = __ldg(p + 3);
    }
}

template <> __device__ __forceinline__ void ld4_dense<T_BF16>(const u8 *wr, unsigned int c,
                                                              float &w0, float &w1, float &w2,
                                                              float &w3) {
    const unsigned short *p = (const unsigned short *)wr + c;
    if (((unsigned long long)p & 7) == 0) {
        const uint2 v = __ldg((const uint2 *)p);
        w0 = __int_as_float((v.x & 0xffffu) << 16);
        w1 = __int_as_float(v.x & 0xffff0000u);
        w2 = __int_as_float((v.y & 0xffffu) << 16);
        w3 = __int_as_float(v.y & 0xffff0000u);
    } else {
        w0 = __int_as_float((unsigned int)__ldg(p) << 16);
        w1 = __int_as_float((unsigned int)__ldg(p + 1) << 16);
        w2 = __int_as_float((unsigned int)__ldg(p + 2) << 16);
        w3 = __int_as_float((unsigned int)__ldg(p + 3) << 16);
    }
}

template <> __device__ __forceinline__ void ld4_dense<T_F16>(const u8 *wr, unsigned int c,
                                                             float &w0, float &w1, float &w2,
                                                             float &w3) {
    const unsigned short *p = (const unsigned short *)wr + c;
    if (((unsigned long long)p & 7) == 0) {
        const uint2 v = __ldg((const uint2 *)p);
        w0 = h2f(v.x & 0xffffu);
        w1 = h2f(v.x >> 16);
        w2 = h2f(v.y & 0xffffu);
        w3 = h2f(v.y >> 16);
    } else {
        w0 = h2f(__ldg(p));
        w1 = h2f(__ldg(p + 1));
        w2 = h2f(__ldg(p + 2));
        w3 = h2f(__ldg(p + 3));
    }
}

// Coalesced warp-per-row matvec for 1-value types (F32, BF16, F16, K4.1):
// - F32: `float4` (4 floats = 16 B/lane = 128 floats/iter per warp)
// - BF16/F16: `uint4` (8 halves = 16 B/lane = 256 halves/iter per warp, 128-bit coalesced loads!)
// Separate `n == 1` specialization keeps register count minimal (~20 regs) for decode.
template <int T>
__device__ void matvec_dense_1_impl(float *y, const u8 *w, const float *x, unsigned int rows,
                                    unsigned int cols, unsigned int row_bytes) {
    const unsigned int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const u8 *wr = w + (unsigned long long)row * row_bytes;
    float acc = 0.0f;
    if constexpr (T == T_BF16) {
        if (((unsigned long long)wr & 15) == 0 && (cols & 7) == 0) {
            for (unsigned int c = 8 * threadIdx.x; c < cols; c += 256) {
                const uint4 pk = __ldg((const uint4 *)((const unsigned short *)wr + c));
                const float4 x0 = __ldg((const float4 *)(x + c));
                const float4 x1 = __ldg((const float4 *)(x + c + 4));
                acc = fmaf(__int_as_float((pk.x & 0xffffu) << 16), x0.x, acc);
                acc = fmaf(__int_as_float(pk.x & 0xffff0000u), x0.y, acc);
                acc = fmaf(__int_as_float((pk.y & 0xffffu) << 16), x0.z, acc);
                acc = fmaf(__int_as_float(pk.y & 0xffff0000u), x0.w, acc);
                acc = fmaf(__int_as_float((pk.z & 0xffffu) << 16), x1.x, acc);
                acc = fmaf(__int_as_float(pk.z & 0xffff0000u), x1.y, acc);
                acc = fmaf(__int_as_float((pk.w & 0xffffu) << 16), x1.z, acc);
                acc = fmaf(__int_as_float(pk.w & 0xffff0000u), x1.w, acc);
            }
        } else {
            for (unsigned int c = 4 * threadIdx.x; c < cols; c += 128) {
                float w0, w1, w2, w3;
                ld4_dense<T_BF16>(wr, c, w0, w1, w2, w3);
                const float4 xv = __ldg((const float4 *)(x + c));
                acc = fmaf(w0, xv.x, acc);
                acc = fmaf(w1, xv.y, acc);
                acc = fmaf(w2, xv.z, acc);
                acc = fmaf(w3, xv.w, acc);
            }
        }
    } else if constexpr (T == T_F16) {
        if (((unsigned long long)wr & 15) == 0 && (cols & 7) == 0) {
            for (unsigned int c = 8 * threadIdx.x; c < cols; c += 256) {
                const uint4 pk = __ldg((const uint4 *)((const unsigned short *)wr + c));
                const float4 x0 = __ldg((const float4 *)(x + c));
                const float4 x1 = __ldg((const float4 *)(x + c + 4));
                acc = fmaf(h2f(pk.x & 0xffffu), x0.x, acc);
                acc = fmaf(h2f(pk.x >> 16), x0.y, acc);
                acc = fmaf(h2f(pk.y & 0xffffu), x0.z, acc);
                acc = fmaf(h2f(pk.y >> 16), x0.w, acc);
                acc = fmaf(h2f(pk.z & 0xffffu), x1.x, acc);
                acc = fmaf(h2f(pk.z >> 16), x1.y, acc);
                acc = fmaf(h2f(pk.w & 0xffffu), x1.z, acc);
                acc = fmaf(h2f(pk.w >> 16), x1.w, acc);
            }
        } else {
            for (unsigned int c = 4 * threadIdx.x; c < cols; c += 128) {
                float w0, w1, w2, w3;
                ld4_dense<T_F16>(wr, c, w0, w1, w2, w3);
                const float4 xv = __ldg((const float4 *)(x + c));
                acc = fmaf(w0, xv.x, acc);
                acc = fmaf(w1, xv.y, acc);
                acc = fmaf(w2, xv.z, acc);
                acc = fmaf(w3, xv.w, acc);
            }
        }
    } else {
        for (unsigned int c = 4 * threadIdx.x; c < cols; c += 128) {
            float w0, w1, w2, w3;
            ld4_dense<T>(wr, c, w0, w1, w2, w3);
            const float4 xv = __ldg((const float4 *)(x + c));
            acc = fmaf(w0, xv.x, acc);
            acc = fmaf(w1, xv.y, acc);
            acc = fmaf(w2, xv.z, acc);
            acc = fmaf(w3, xv.w, acc);
        }
    }
    const float s = warp_sum(acc);
    if (threadIdx.x == 0) y[row] = s;
}

template <int T, int NC>
__device__ void matvec_dense_nc_impl(float *y, const u8 *w, const float *x, unsigned int rows,
                                     unsigned int cols, unsigned int row_bytes, unsigned int n) {
    const unsigned int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const unsigned int t0 = blockIdx.y * NC;
    const unsigned int nt = min((unsigned int)NC, n - t0);
    const u8 *wr = w + (unsigned long long)row * row_bytes;
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    if constexpr (T == T_BF16 || T == T_F16) {
        if (((unsigned long long)wr & 15) == 0 && (cols & 7) == 0) {
            for (unsigned int c = 8 * threadIdx.x; c < cols; c += 256) {
                const uint4 pk = __ldg((const uint4 *)((const unsigned short *)wr + c));
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if constexpr (T == T_BF16) {
                    w0 = __int_as_float((pk.x & 0xffffu) << 16);
                    w1 = __int_as_float(pk.x & 0xffff0000u);
                    w2 = __int_as_float((pk.y & 0xffffu) << 16);
                    w3 = __int_as_float(pk.y & 0xffff0000u);
                    w4 = __int_as_float((pk.z & 0xffffu) << 16);
                    w5 = __int_as_float(pk.z & 0xffff0000u);
                    w6 = __int_as_float((pk.w & 0xffffu) << 16);
                    w7 = __int_as_float(pk.w & 0xffff0000u);
                } else {
                    w0 = h2f(pk.x & 0xffffu);
                    w1 = h2f(pk.x >> 16);
                    w2 = h2f(pk.y & 0xffffu);
                    w3 = h2f(pk.y >> 16);
                    w4 = h2f(pk.z & 0xffffu);
                    w5 = h2f(pk.z >> 16);
                    w6 = h2f(pk.w & 0xffffu);
                    w7 = h2f(pk.w >> 16);
                }
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    if (t < nt) {
                        const float *xp = x + (unsigned long long)(t0 + t) * cols + c;
                        const float4 x0 = __ldg((const float4 *)xp);
                        const float4 x1 = __ldg((const float4 *)(xp + 4));
                        acc[t] = fmaf(w0, x0.x, acc[t]);
                        acc[t] = fmaf(w1, x0.y, acc[t]);
                        acc[t] = fmaf(w2, x0.z, acc[t]);
                        acc[t] = fmaf(w3, x0.w, acc[t]);
                        acc[t] = fmaf(w4, x1.x, acc[t]);
                        acc[t] = fmaf(w5, x1.y, acc[t]);
                        acc[t] = fmaf(w6, x1.z, acc[t]);
                        acc[t] = fmaf(w7, x1.w, acc[t]);
                    }
                }
            }
        } else {
            for (unsigned int c = 4 * threadIdx.x; c < cols; c += 128) {
                float w0, w1, w2, w3;
                ld4_dense<T>(wr, c, w0, w1, w2, w3);
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    if (t < nt) {
                        const float4 xv = __ldg((const float4 *)(x + (unsigned long long)(t0 + t) * cols + c));
                        acc[t] = fmaf(w0, xv.x, acc[t]);
                        acc[t] = fmaf(w1, xv.y, acc[t]);
                        acc[t] = fmaf(w2, xv.z, acc[t]);
                        acc[t] = fmaf(w3, xv.w, acc[t]);
                    }
                }
            }
        }
    } else {
        for (unsigned int c = 4 * threadIdx.x; c < cols; c += 128) {
            float w0, w1, w2, w3;
            ld4_dense<T>(wr, c, w0, w1, w2, w3);
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t < nt) {
                    const float4 xv = __ldg((const float4 *)(x + (unsigned long long)(t0 + t) * cols + c));
                    acc[t] = fmaf(w0, xv.x, acc[t]);
                    acc[t] = fmaf(w1, xv.y, acc[t]);
                    acc[t] = fmaf(w2, xv.z, acc[t]);
                    acc[t] = fmaf(w3, xv.w, acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (threadIdx.x == 0) y[(unsigned long long)(t0 + t) * rows + row] = s;
        }
    }
}

template <int T>
__device__ void matvec_dense_r1_impl(float *y, const u8 *w, const float *x, unsigned int cols,
                                     unsigned int n) {
    const unsigned int t0 = blockIdx.y * MV_MAX_COLS;
    const unsigned int nt = min((unsigned int)MV_MAX_COLS, n - t0);
    const unsigned int tid = threadIdx.y * 32 + threadIdx.x;
    float acc[MV_MAX_COLS];
#pragma unroll
    for (int t = 0; t < MV_MAX_COLS; ++t) acc[t] = 0.0f;
    for (unsigned int c = 4 * tid; c < cols; c += 4 * 32 * MV_WARPS) {
        float w0, w1, w2, w3;
        ld4_dense<T>(w, c, w0, w1, w2, w3);
#pragma unroll
        for (int t = 0; t < MV_MAX_COLS; ++t) {
            if (t < nt) {
                const float *xp = x + (unsigned long long)(t0 + t) * cols + c;
                const float4 xv = __ldg((const float4 *)xp);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
    __shared__ float part[MV_WARPS][MV_MAX_COLS];
#pragma unroll
    for (int t = 0; t < MV_MAX_COLS; ++t) {
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (threadIdx.x == 0) part[threadIdx.y][t] = s;
        }
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < nt) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < MV_WARPS; ++k) s += part[k][threadIdx.x];
        y[t0 + threadIdx.x] = s;
    }
}

#define MATVEC_DENSE_KERNELS(NAME, T)                                                           \
    extern "C" __global__ void matvec_dense_1_##NAME(float *y, const u8 *w, const float *x,     \
                                                     unsigned int rows, unsigned int cols,      \
                                                     unsigned int row_bytes) {                  \
        matvec_dense_1_impl<T>(y, w, x, rows, cols, row_bytes);                                 \
    }                                                                                           \
    extern "C" __global__ void matvec_dense_4_##NAME(float *y, const u8 *w, const float *x,     \
                                                     unsigned int rows, unsigned int cols,      \
                                                     unsigned int row_bytes, unsigned int n) {  \
        matvec_dense_nc_impl<T, 4>(y, w, x, rows, cols, row_bytes, n);                          \
    }                                                                                           \
    extern "C" __global__ void matvec_dense_##NAME(float *y, const u8 *w, const float *x,       \
                                                   unsigned int rows, unsigned int cols,        \
                                                   unsigned int row_bytes, unsigned int n) {    \
        matvec_dense_nc_impl<T, MV_MAX_COLS>(y, w, x, rows, cols, row_bytes, n);                \
    }                                                                                           \
    extern "C" __global__ void matvec_dense_r1_##NAME(float *y, const u8 *w, const float *x,    \
                                                      unsigned int cols, unsigned int n) {      \
        matvec_dense_r1_impl<T>(y, w, x, cols, n);                                              \
    }

MATVEC_DENSE_KERNELS(f32, T_F32)
MATVEC_DENSE_KERNELS(bf16, T_BF16)
MATVEC_DENSE_KERNELS(f16, T_F16)

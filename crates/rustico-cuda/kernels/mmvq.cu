// Quantized matrix × few vectors with integer dot products: the activations are quantized to
// q8_1 (blocks of 32 int8 with an f16 scale and the f16 scaled sum), the weights stay in their
// GGUF blocks and each thread multiplies `vdr` 32-bit words of one block with `dp4a`.
//
// Ported from llama.cpp (MIT, commit 5c28615b8): `ggml/src/ggml-cuda/vecdotq.cuh`
// (`vec_dot_*_q8_1`), `mmvq.cu` (`mul_mat_vec_q`, the generic/Ampere parameters: 4 warps for up
// to 4 tokens, 2 for 5–8; 1 row per block for one token, 2 otherwise) and `quantize.cu`
// (`quantize_q8_1`). Differences: blocks are addressed by byte offset (rustico keeps the GGUF
// byte layout and has no block structs); IQ1_M uses the CPU `iq1s_grid` (signed bytes) instead of
// ggml's offset `iq1s_grid_gpu`, so its delta is ±IQ1M_DELTA instead of -1 ± IQ1M_DELTA (same
// value); rows beyond the matrix are clamped instead of skipped.
#include "common.cuh"
#include "iq_tables.cuh"

typedef unsigned char u8;

#define QK8_1 32
#define Q8_1_BYTES 36  // half2 ds + 32 int8

// ggml type ids
#define T_Q8_0 8
#define T_Q4_K 12
#define T_Q5_K 13
#define T_Q6_K 14
#define T_IQ2_XXS 16
#define T_IQ2_XS 17
#define T_IQ3_XXS 18
#define T_IQ3_S 21
#define T_IQ2_S 22
#define T_IQ4_XS 23
#define T_IQ1_M 29

#define IQ1M_DELTA 0.125f

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float half_at(const u8 *p) { return h2f(*(const unsigned short *)p); }

// 32-bit word i of x, with 2-byte (b2) or 4-byte (b4) alignment.
__device__ __forceinline__ int get_int_b2(const void *x, int i32) {
    const unsigned short *x16 = (const unsigned short *)x;
    return x16[2 * i32] | (x16[2 * i32 + 1] << 16);
}
__device__ __forceinline__ int get_int_b4(const void *x, int i32) { return ((const int *)x)[i32]; }

// q8_1 block b of the token row `q`: scale and quants.
__device__ __forceinline__ float q8_d(const u8 *q, int b) { return half_at(q + b * Q8_1_BYTES); }
__device__ __forceinline__ const int *q8_qs(const u8 *q, int b) {
    return (const int *)(q + b * Q8_1_BYTES + 4);
}

// Signed 4 × int8 dot product plus c (ggml_cuda_dp4a).
__device__ __forceinline__ int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }
__device__ __forceinline__ int dp4a(unsigned int a, int b, int c) { return __dp4a((int)a, b, c); }

__device__ __forceinline__ unsigned int unpack_ksigns(const u8 v) {
    const unsigned int p = __popc(v) & 1;
    const unsigned int s = v ^ p << 7;
    return s * 0x01010101;
}

__device__ __align__(16) const signed char kvalues_iq4nl_a[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int2 get_int_from_table_16(const int &q4, const signed char *table) {
    const unsigned int *table32 = (const unsigned int *)table;
    unsigned int tmp[2];
    const unsigned int sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (unsigned int i = 0; i < 2; ++i) {
        const unsigned int shift = 16 * i;
        const unsigned int low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const unsigned int high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Per type: values per block (qk), 32-bit words of quants per block (qi), words per thread (vdr),
// bytes per block (ts), rows per block for one token (r1).
template <int T> struct MV;
#define MVT(T, QK, QI, VDR, TS, R1)                                                       \
    template <> struct MV<T> {                                                            \
        static constexpr int qk = QK, qi = QI, vdr = VDR, ts = TS, r1 = R1;               \
    };
MVT(T_Q8_0, 32, 8, 2, 34, 1)
MVT(T_Q4_K, 256, 32, 2, 144, 1)
MVT(T_Q5_K, 256, 32, 2, 176, 1)
MVT(T_Q6_K, 256, 32, 2, 210, 1)
MVT(T_IQ2_XXS, 256, 16, 2, 66, 1)
MVT(T_IQ2_XS, 256, 16, 2, 74, 1)
MVT(T_IQ2_S, 256, 16, 2, 82, 1)
MVT(T_IQ3_XXS, 256, 16, 2, 98, 1)
MVT(T_IQ3_S, 256, 16, 2, 110, 1)
MVT(T_IQ1_M, 256, 8, 1, 56, 2)
MVT(T_IQ4_XS, 256, 32, 4, 136, 1)

// The dot product of the part `iqs` of weight block `b` with the q8_1 blocks `q` (the blocks that
// cover weight block b, q8 block 0 aligned with its first value).
template <int T> __device__ __forceinline__ float vec_dot(const u8 *b, const u8 *q, int iqs);

template <> __device__ __forceinline__ float vec_dot<T_Q8_0>(const u8 *b, const u8 *q, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        sumi = dp4a(get_int_b2(b + 2, iqs + i), q8_qs(q, 0)[iqs + i], sumi);
    return half_at(b) * q8_d(q, 0) * (float)sumi;
}

// The 6-bit scales/mins of Q4_K/Q5_K sub-blocks j..j+1 (j = bq8_offset / 2... as in ggml).
__device__ __forceinline__ void k_scales(const u8 *b, int bq8_offset, u8 *sc, u8 *m) {
    const unsigned short *scales = (const unsigned short *)(b + 4);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const unsigned int s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const unsigned int hi = (unsigned int)-(int)(j >= 2);
    unsigned short aux[2];
    aux[0] = (unsigned short)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (unsigned short)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const u8 *a = (const u8 *)aux;
    sc[0] = a[0];
    sc[1] = a[1];
    m[0] = a[2];
    m[1] = a[3];
}

template <> __device__ __forceinline__ float vec_dot<T_Q4_K>(const u8 *b, const u8 *q, int iqs) {
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int *q4 = (const int *)(b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int v0 = q4[0], v1 = q4[4];
    u8 sc[2], m[2];
    k_scales(b, bq8_offset, sc, m);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int *q8 = q8_qs(q, bq8_offset + i) + ((iqs / 2) % 4);
        const float d8 = q8_d(q, bq8_offset + i);
        const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a(v1i, q8[4], dp4a(v0i, q8[0], 0));
        const int dot2 = dp4a(0x01010101, q8[4], dp4a(0x01010101, q8[0], 0));
        sumf_d += d8 * (dot1 * sc[i]);
        sumf_m += d8 * (dot2 * m[i]);
    }
    return half_at(b) * sumf_d - half_at(b + 2) * sumf_m;
}

template <> __device__ __forceinline__ float vec_dot<T_Q5_K>(const u8 *b, const u8 *q, int iqs) {
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int *ql = (const int *)(b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int *qh = (const int *)(b + 16 + 4 * ((iqs / 2) % 4));
    const int vl0 = ql[0], vl1 = ql[4];
    const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
    u8 sc[2], m[2];
    k_scales(b, bq8_offset, sc, m);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int *q8 = q8_qs(q, bq8_offset + i) + ((iqs / 2) % 4);
        const float d8 = q8_d(q, bq8_offset + i);
        const int v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
        const int v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        const int dot1 = dp4a(v0i, q8[0], dp4a(v1i, q8[4], 0));
        const int dot2 = dp4a(0x01010101, q8[0], dp4a(0x01010101, q8[4], 0));
        sumf_d += d8 * (dot1 * sc[i]);
        sumf_m += d8 * (dot2 * m[i]);
    }
    return half_at(b) * sumf_d - half_at(b + 2) * sumf_m;
}

template <> __device__ __forceinline__ float vec_dot<T_Q6_K>(const u8 *b, const u8 *q, int iqs) {
    // ql @0 (128), qh @128 (64), scales @192 (16 int8), d @208
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    int vl[2], vh[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        vl[j] = get_int_b2(b, iqs + j);
        vh[j] = get_int_b2(b + 128, 8 * (iqs / 16) + iqs % 8 + j) >> vh_shift;
    }
    const signed char *scales = (const signed char *)(b + 192) + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int *q8 = q8_qs(q, bq8_offset + 2 * i);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = q8[iqs % 8 + j];
            const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = dp4a(vil | vih, u, sumi);
            sumi = dp4a(0xE0E0E0E0, u, sumi);  // - 32 per value
        }
        sumf += q8_d(q, bq8_offset + 2 * i) * (sumi * sc);
    }
    return half_at(b + 208) * sumf;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ2_XXS>(const u8 *b, const u8 *q, int iqs) {
    const u8 *qs = b + 2;
    const int q2 = get_int_b2(qs, iqs);
    const u8 *aux8 = (const u8 *)&q2;
    const unsigned int aux32 = get_int_b2(qs, iqs + 1);
    const int *u = q8_qs(q, iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const unsigned long long g = iq2xxs_grid[aux8[k0 / 2]];
        const unsigned int signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4((unsigned int)g ^ signs0, signs0);
        sumi = dp4a(grid0, u[k0], sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4((unsigned int)(g >> 32) ^ signs1, signs1);
        sumi = dp4a(grid1, u[k0 + 1], sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return half_at(b) * q8_d(q, iqs / 2) * sumi;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ2_XS>(const u8 *b, const u8 *q, int iqs) {
    const u8 *qs = b + 2;
    const int2 packed = make_int2(get_int_b2(qs, iqs), get_int_b2(qs, iqs + 1));
    const unsigned short *q2 = (const unsigned short *)&packed;
    const u8 scale = b[66 + iqs / 2];
    const int ls0 = scale & 0x0F, ls1 = scale >> 4;
    const int *u = q8_qs(q, iqs / 2);
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const unsigned long long g = iq2xs_grid[q2[l0 / 2] & 0x1FF];
        const unsigned int signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4((unsigned int)g ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4((unsigned int)(g >> 32) ^ signs1, signs1);
        if (l0 < 4) {
            sumi0 = dp4a(grid_l, u[l0], sumi0);
            sumi0 = dp4a(grid_h, u[l0 + 1], sumi0);
        } else {
            sumi1 = dp4a(grid_l, u[l0], sumi1);
            sumi1 = dp4a(grid_h, u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return half_at(b) * q8_d(q, iqs / 2) * sumi;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ2_S>(const u8 *b, const u8 *q, int iqs) {
    const u8 *qs = b + 2;  // 32 grid bytes then 32 sign bytes
    const int qs_packed = get_int_b2(qs, iqs / 2);
    const u8 *qsb = (const u8 *)&qs_packed;
    const int qh = b[66 + iqs / 2];
    const int signs_packed_32 = get_int_b2(qs, 8 + iqs / 2);
    const u8 *s8 = (const u8 *)&signs_packed_32;
    const u8 scale = b[74 + iqs / 2];
    const int ls0 = scale & 0x0F, ls1 = scale >> 4;
    const int *u = q8_qs(q, iqs / 2);
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const unsigned long long g = iq2s_grid[qsb[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const int signs0 = __vcmpne4(((s8[l0 / 2] & 0x03) << 7) | ((s8[l0 / 2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((s8[l0 / 2] & 0x30) << 3) | ((s8[l0 / 2] & 0xC0) << 17), 0);
        const int grid_l = __vsub4((unsigned int)g ^ signs0, signs0);
        const int grid_h = __vsub4((unsigned int)(g >> 32) ^ signs1, signs1);
        if (l0 < 4) {
            sumi0 = dp4a(grid_l, u[l0], sumi0);
            sumi0 = dp4a(grid_h, u[l0 + 1], sumi0);
        } else {
            sumi1 = dp4a(grid_l, u[l0], sumi1);
            sumi1 = dp4a(grid_h, u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return half_at(b) * q8_d(q, iqs / 2) * sumi;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ3_XXS>(const u8 *b, const u8 *q, int iqs) {
    const u8 *qs = b + 2;  // 64 grid bytes then 32 bytes of scales and signs
    const int2 packed = make_int2(get_int_b2(qs, iqs), get_int_b2(qs, iqs + 1));
    const u8 *q3 = (const u8 *)&packed;
    const unsigned int aux32 = get_int_b2(qs, 16 + iqs / 2);
    const int *u = q8_qs(q, iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const unsigned int signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(iq3xxs_grid[q3[l0]] ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(iq3xxs_grid[q3[l0 + 1]] ^ signs1, signs1);
        sumi = dp4a(grid_l, u[l0], sumi);
        sumi = dp4a(grid_h, u[l0 + 1], sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return half_at(b) * q8_d(q, iqs / 2) * sumi;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ3_S>(const u8 *b, const u8 *q, int iqs) {
    // d @0, qs @2 (64), qh @66 (8), signs @74 (32), scales @106 (4)
    const u8 *qs = b + 2;
    const int2 packed = make_int2(get_int_b2(qs, iqs), get_int_b2(qs, iqs + 1));
    const u8 *qsb = (const u8 *)&packed;
    const int qh = b[66 + iqs / 2];
    const int signs_packed_32 = get_int_b2(b + 74, iqs / 2);
    const u8 *s8 = (const u8 *)&signs_packed_32;
    const int *u = q8_qs(q, iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const unsigned int g0 = iq3s_grid[qsb[l0] | ((qh << (8 - l0)) & 0x100)];
        const unsigned int g1 = iq3s_grid[qsb[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const int signs0 = __vcmpne4(((s8[l0 / 2] & 0x03) << 7) | ((s8[l0 / 2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(((s8[l0 / 2] & 0x30) << 3) | ((s8[l0 / 2] & 0xC0) << 17), 0);
        const int grid_l = __vsub4(g0 ^ signs0, signs0);
        const int grid_h = __vsub4(g1 ^ signs1, signs1);
        sumi = dp4a(grid_l, u[l0], sumi);
        sumi = dp4a(grid_h, u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((b[106 + iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return half_at(b) * q8_d(q, iqs / 2) * sumi;
}

template <> __device__ __forceinline__ float vec_dot<T_IQ1_M>(const u8 *b, const u8 *q, int iqs) {
    // qs @0 (32), qh @32 (16), scales @48 (8)
    const int qs_packed = get_int_b4(b, iqs);
    const u8 *qs = (const u8 *)&qs_packed;
    const int *u = q8_qs(q, iqs);
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = b[32 + 2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const unsigned long long g = iq1s_grid[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        sumi[l0 / 4] = dp4a((int)(unsigned int)g, u[l0], sumi[l0 / 4]);
        sumi[l0 / 4] = dp4a((int)(unsigned int)(g >> 32), u[l0 + 1], sumi[l0 / 4]);
        const float delta = (qhl & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA;
        const int sumy = dp4a(u[l0 + 1], 0x01010101, dp4a(u[l0], 0x01010101, 0));
        sumf[l0 / 4] += delta * sumy;
    }
    const unsigned short *sc = (const unsigned short *)(b + 48);
    const unsigned short scale =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = h2f(scale) * q8_d(q, iqs);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

template <> __device__ __forceinline__ float vec_dot<T_IQ4_XS>(const u8 *b, const u8 *q, int iqs) {
    // d @0, scales_h @2 (u16), scales_l @4 (4), qs @8 (128)
    const int *u = q8_qs(q, iqs / 4);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(b + 8, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl_a);
        sumi = dp4a(v.x, u[j], sumi);
        sumi = dp4a(v.y, u[j + 4], sumi);
    }
    const unsigned short scales_h = *(const unsigned short *)(b + 2);
    const int ls = ((b[4 + iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    return half_at(b) * q8_d(q, iqs / 4) * sumi;
}

// y[t0 + j][row] = W[row] · x[t0 + j] for j < min(NC, n - t0), t0 = blockIdx.y · NC.
// xq: n token rows of cols / 32 q8_1 blocks.
template <int T, int NC>
__device__ void mmvq_impl(float *y, const u8 *w, const u8 *xq, unsigned int rows,
                          unsigned int cols, unsigned int row_bytes, unsigned int n,
                          unsigned int chunk) {
    constexpr int qk = MV<T>::qk, qi = MV<T>::qi, vdr = MV<T>::vdr, ts = MV<T>::ts;
    // The same split of K at every NC: a row's sum is the same whatever the batch it is in
    // (decode of several sequences, verification of drafted tokens), up to 16 rows.
    constexpr int nwarps = 4;
    constexpr int rpb = NC == 1 ? MV<T>::r1 : 2;
    constexpr int bpi = vdr * nwarps * 32 / qi;  // blocks per iteration
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const unsigned int row0 = rpb * blockIdx.x;
    const unsigned int t0 = chunk * NC;
    const unsigned int nt = min((unsigned int)NC, n - t0);
    const int bpr = cols / qk;
    const unsigned int xstride = (cols / QK8_1) * Q8_1_BYTES;
    const u8 *xb = xq + (unsigned long long)t0 * xstride;
    const u8 *wr[rpb];
#pragma unroll
    for (int i = 0; i < rpb; ++i)
        wr[i] = w + (unsigned long long)min(row0 + i, rows - 1) * row_bytes;

    float tmp[NC][rpb];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < rpb; ++i) tmp[j][i] = 0.0f;

    const int kqs = vdr * (tid % (qi / vdr));
    for (int kbx = tid / (qi / vdr); kbx < bpr; kbx += bpi) {
        const int kby = kbx * (qk / QK8_1);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nt) {
#pragma unroll
                for (int i = 0; i < rpb; ++i)
                    tmp[j][i] += vec_dot<T>(wr[i] + kbx * ts, xb + j * xstride + kby * Q8_1_BYTES, kqs);
            }
        }
    }

    __shared__ float part[nwarps > 1 ? nwarps - 1 : 1][NC][rpb][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < rpb; ++i) part[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) tmp[j][i] += part[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
        }
    }
    if (threadIdx.x < rpb) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float v = tmp[j][0];
#pragma unroll
            for (int i = 1; i < rpb; ++i)
                if (threadIdx.x == i) v = tmp[j][i];
            const unsigned int row = row0 + threadIdx.x;
            if (j < nt && row < rows) y[(unsigned long long)(t0 + j) * rows + row] = v;
        }
    }
}

// Rows of at most 64 threads (`bpr · qi / vdr`, whole matrix): with mmvq_impl's split of K only
// the first WPR (1 or 2) warps of a block have work, the others add zeros. Here a block of four
// warps takes 4 / WPR rows, WPR warps each; thread (warp w of its row, lane l) takes the blocks
// and words of thread 32·w + l of mmvq_impl, and the row's sum is formed in the same order:
// warp 0's partial, plus warp 1's, plus the zeros of the idle warps, then warp_sum. The same
// bits, row by row, as mmvq_impl at every NC. The host picks it only for one token.
template <int T, int WPR>
__device__ void mmvq_warp_rows(float *y, const u8 *w, const u8 *xq, unsigned int rows,
                               unsigned int cols, unsigned int row_bytes) {
    constexpr int qk = MV<T>::qk, qi = MV<T>::qi, vdr = MV<T>::vdr, ts = MV<T>::ts;
    constexpr int bpi = vdr * 4 * 32 / qi;  // mmvq_impl's stride (4 warps)
    constexpr int rpb = 4 / WPR;
    const int wi = threadIdx.y % WPR, ri = threadIdx.y / WPR;
    const unsigned int row = rpb * blockIdx.x + ri;
    const int tid = 32 * wi + threadIdx.x;
    const int bpr = cols / qk;
    float tmp = 0.0f;
    if (row < rows) {
        const u8 *wr = w + (unsigned long long)row * row_bytes;
        const int kqs = vdr * (tid % (qi / vdr));
        for (int kbx = tid / (qi / vdr); kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
            tmp += vec_dot<T>(wr + kbx * ts, xq + kby * Q8_1_BYTES, kqs);
        }
    }
    if constexpr (WPR == 2) {
        __shared__ float part[2][32];
        if (wi == 1) part[ri][threadIdx.x] = tmp;
        __syncthreads();
        if (wi == 1) return;
        tmp += part[ri][threadIdx.x];
        tmp += 0.0f;  // mmvq_impl's idle warps 2 and 3
        tmp += 0.0f;
    }
    if (row >= rows) return;  // whole warps
    tmp = warp_sum(tmp);
    if (threadIdx.x == 0) y[row] = tmp;
}

// Value i of a q8_1 row set (one call per lane of a whole warp: the warp is one block).
__device__ __forceinline__ void store_q8_1(u8 *y, unsigned long long i, float xi) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float d = amax / 127.0f;
    const int qv = amax == 0.0f ? 0 : (int)roundf(xi / d);
    int sum = qv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    u8 *blk = y + (i / QK8_1) * Q8_1_BYTES;
    const unsigned int iqs = i % QK8_1;
    ((signed char *)blk)[4 + iqs] = (signed char)qv;
    if (iqs == 0) {
        unsigned short *ds = (unsigned short *)blk;
        ds[0] = f2h(d);
        ds[1] = f2h(d * (float)sum);
    }
}

// x (n × cols f32, cols a multiple of 32) → q8_1 blocks: one thread per value, a warp per block.
extern "C" __global__ void quantize_q8_1(u8 *y, const float *x, unsigned long long total) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) return;  // total is a multiple of 32: whole warps return together
    store_q8_1(y, i, x[i]);
}

// y ← q8_1(silu(gate) · up) with gate = gu[0 .. half), up = gu[half .. 2·half) (half a multiple
// of 32): the SwiGLU of the experts fused with the quantization of the down products' input.
extern "C" __global__ void swiglu_q8_1(u8 *y, const float *gu, unsigned long long half) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= half) return;
    const float g = gu[i];
    store_q8_1(y, i, g / (1.0f + expf(-g)) * gu[half + i]);
}

#define MMVQ_NC(NAME, T, NC)                                                                    \
    extern "C" __global__ void __launch_bounds__(4 * 32, 1)                       \
        mmvq_##NAME##_##NC(float *y, const u8 *w, const u8 *xq, unsigned int rows,              \
                           unsigned int cols, unsigned int row_bytes, unsigned int n) {           \
        mmvq_impl<T, NC>(y, w, xq, rows, cols, row_bytes, n, blockIdx.y);                         \
    }
// One matrix per (expert, token) pair: pair p = blockIdx.y of table z = blockIdx.z multiplies the
// matrix at wptr[z · np + p] by q8_1 row p and writes y row z · np + p (the gate and up products
// of all the experts of a layer in one launch, then the down ones).
#define MMVQ_GROUPED(NAME, T)                                                                   \
    extern "C" __global__ void __launch_bounds__(4 * 32, 1)                                       \
        mmvq_grouped_##NAME(float *y, const unsigned long long *wptr, const u8 *xq,              \
                            unsigned int rows, unsigned int cols, unsigned int row_bytes,         \
                            unsigned int np) {                                                    \
        const unsigned int p = blockIdx.y, z = blockIdx.z;                                        \
        const u8 *w = (const u8 *)wptr[z * np + p];                                               \
        const unsigned long long xs = (unsigned long long)(cols / QK8_1) * Q8_1_BYTES;            \
        mmvq_impl<T, 1>(y + ((unsigned long long)z * np + p) * rows, w, xq + p * xs, rows, cols,  \
                        row_bytes, 1, 0);                                                         \
    }
// The short-row forms (see mmvq_warp_rows): one token, and one matrix per (expert, token) pair.
#define MMVQ_WARP_W(NAME, T, WPR, SFX)                                                          \
    extern "C" __global__ void __launch_bounds__(4 * 32, 1)                                       \
        mmvq_##NAME##_1##SFX(float *y, const u8 *w, const u8 *xq, unsigned int rows,            \
                             unsigned int cols, unsigned int row_bytes) {                         \
        mmvq_warp_rows<T, WPR>(y, w, xq, rows, cols, row_bytes);                                  \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(4 * 32, 1)                                       \
        mmvq_grouped_##NAME##_##SFX(float *y, const unsigned long long *wptr, const u8 *xq,      \
                                    unsigned int rows, unsigned int cols, unsigned int row_bytes, \
                                    unsigned int np) {                                            \
        const unsigned int p = blockIdx.y, z = blockIdx.z;                                        \
        const u8 *w = (const u8 *)wptr[z * np + p];                                               \
        const unsigned long long xs = (unsigned long long)(cols / QK8_1) * Q8_1_BYTES;            \
        mmvq_warp_rows<T, WPR>(y + ((unsigned long long)z * np + p) * rows, w, xq + p * xs,      \
                               rows, cols, row_bytes);                                            \
    }
// The short-row forms (see mmvq_warp_rows): one token (`_1w`, `_1w2`), and one matrix per
// (expert, token) pair (`grouped_*_w`, `grouped_*_w2`).
#define MMVQ_WARP(NAME, T) MMVQ_WARP_W(NAME, T, 1, w) MMVQ_WARP_W(NAME, T, 2, w2)
#define MMVQ(NAME, T)                                                                           \
    MMVQ_NC(NAME, T, 1) MMVQ_NC(NAME, T, 2) MMVQ_NC(NAME, T, 4) MMVQ_NC(NAME, T, 8)               \
    MMVQ_GROUPED(NAME, T) MMVQ_WARP(NAME, T)

MMVQ(q8_0, T_Q8_0)
MMVQ(q4_k, T_Q4_K)
MMVQ(q5_k, T_Q5_K)
MMVQ(q6_k, T_Q6_K)
MMVQ(iq2_xxs, T_IQ2_XXS)
MMVQ(iq2_xs, T_IQ2_XS)
MMVQ(iq2_s, T_IQ2_S)
MMVQ(iq3_xxs, T_IQ3_XXS)
MMVQ(iq3_s, T_IQ3_S)
MMVQ(iq1_m, T_IQ1_M)
MMVQ(iq4_xs, T_IQ4_XS)

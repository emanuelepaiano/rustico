// Basic f32 kernels: RMSNorm, softmax, SwiGLU, residual add, RoPE, embedding gather.
//
// Reductions follow the structure of ggml-cuda (llama.cpp `ggml/src/ggml-cuda/norm.cu`,
// `softmax.cu`, MIT, commit 5c28615b8): one block per row, warp shuffles then shared memory.
// RoPE computes the angles with the same multiplication recurrence as ggml's CPU backend (and the
// rustico reference), with `theta_scale` passed from the host, so the angles match bit for bit.
#include "common.cuh"

// y[r] = x[r] / sqrt(mean(x[r]²) + eps) · w[r % w_rows] (w may be null: no scale).
extern "C" __global__ void rms_norm_f32(float *y, const float *x, const float *w,
                                        unsigned int w_rows, unsigned int ncols, float eps) {
    __shared__ float scratch[32];
    const unsigned long long row = blockIdx.x;
    const float *xr = x + row * ncols;
    float *yr = y + row * ncols;
    float s = 0.0f;
    for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) s += xr[c] * xr[c];
    s = block_sum(s, scratch);
    const float scale = 1.0f / sqrtf(s / ncols + eps);
    if (w) {
        const float *wr = w + (row % w_rows) * ncols;
        for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) yr[c] = xr[c] * scale * wr[c];
    } else {
        for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) yr[c] = xr[c] * scale;
    }
}

// y[r] = softmax(x[r]): exp(x − max), then times 1/sum.
extern "C" __global__ void softmax_f32(float *y, const float *x, unsigned int ncols) {
    __shared__ float scratch[32];
    const unsigned long long row = blockIdx.x;
    const float *xr = x + row * ncols;
    float *yr = y + row * ncols;
    float m = __int_as_float(0xff800000);  // -inf
    for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) m = fmaxf(m, xr[c]);
    m = block_max(m, scratch);
    float s = 0.0f;
    for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) {
        const float e = expf(xr[c] - m);
        yr[c] = e;
        s += e;
    }
    s = block_sum(s, scratch);
    const float inv = 1.0f / s;
    for (unsigned int c = threadIdx.x; c < ncols; c += blockDim.x) yr[c] *= inv;
}

// out = silu(gate) · up
extern "C" __global__ void swiglu_f32(float *out, const float *gate, const float *up,
                                      unsigned long long n) {
    RUSTICO_FOR_EACH(i, n) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

// y += x
extern "C" __global__ void add_assign_f32(float *y, const float *x, unsigned long long n) {
    RUSTICO_FOR_EACH(i, n) { y[i] += x[i]; }
}

// NeoX / multimodal RoPE in place on x (n_tokens × n_heads × head_dim). One thread per
// (token, head, rotation pair). `pos` has 4 positions (t, h, w, e) per token. Sections all zero:
// plain NeoX; otherwise M-RoPE, interleaved (Qwen3-VL) or contiguous.
extern "C" __global__ void rope_f32(float *x, const int *pos, unsigned int n_tokens,
                                    unsigned int n_heads, unsigned int head_dim,
                                    unsigned int n_dims, float theta_scale, unsigned int s0,
                                    unsigned int s1, unsigned int s2, unsigned int s3,
                                    unsigned int interleaved) {
    const unsigned int half = n_dims / 2;
    const unsigned long long total = (unsigned long long)n_tokens * n_heads * half;
    RUSTICO_FOR_EACH(idx, total) {
        const unsigned int i = idx % half;
        const unsigned long long th = idx / half;  // token · n_heads + head
        const unsigned int t = th / n_heads;
        const int *p = pos + 4 * t;
        const unsigned int sect_dims = s0 + s1 + s2 + s3;
        int k = 0;
        if (sect_dims > 0) {
            const unsigned int sector = i % sect_dims;
            if (interleaved) {
                if (sector % 3 == 1 && sector < 3 * s1) k = 1;
                else if (sector % 3 == 2 && sector < 3 * s2) k = 2;
                else if (sector % 3 == 0 && sector < 3 * s0) k = 0;
                else k = 3;
            } else if (sector < s0) k = 0;
            else if (sector < s0 + s1) k = 1;
            else if (sector < s0 + s1 + s2) k = 2;
            else k = 3;
        }
        float theta = (float)p[k];
        for (unsigned int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        float *h = x + th * head_dim;
        const float x0 = h[i], x1 = h[i + half];
        h[i] = x0 * c - x1 * s;
        h[i + half] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float((unsigned int)h << 16);
}

// out[t] = table[ids[t]] as f32; rows of `ncols`. Out-of-range ids give NaN rows.
#define GET_ROWS(NAME, T, CONV)                                                            \
    extern "C" __global__ void NAME(float *out, const T *table, const unsigned int *ids,   \
                                    unsigned int n, unsigned int ncols, unsigned int rows) { \
        const unsigned long long total = (unsigned long long)n * ncols;                    \
        RUSTICO_FOR_EACH(idx, total) {                                                     \
            const unsigned int t = idx / ncols, c = idx % ncols;                           \
            const unsigned int r = ids[t];                                                 \
            out[idx] = r < rows ? CONV(table[(unsigned long long)r * ncols + c]) : __int_as_float(0x7fc00000); \
        }                                                                                  \
    }

#define IDENTITY(v) (v)
GET_ROWS(get_rows_f32, float, IDENTITY)
GET_ROWS(get_rows_f16, unsigned short, f16_to_f32)
GET_ROWS(get_rows_bf16, unsigned short, bf16_to_f32)

// ---- GPU argmax and top-k per row (K1.1) -------------------------------------------------------
// Ties go to the lower column index, matching `rustico_backend::host::top_k`.

__device__ __forceinline__ bool pair_better(float v, unsigned int i, float bv, unsigned int bi) {
    if (i == 0xffffffffu) return false;
    if (bi == 0xffffffffu) return true;
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void block_argmax_pair(float &v, unsigned int &idx, float *sv,
                                                  unsigned int *si) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, v, o);
        const unsigned int oi = __shfl_xor_sync(0xffffffff, idx, o);
        if (pair_better(ov, oi, v, idx)) {
            v = ov;
            idx = oi;
        }
    }
    __syncthreads();
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < nwarps ? sv[lane] : 0.0f;
        idx = lane < nwarps ? si[lane] : 0xffffffffu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, v, o);
            const unsigned int oi = __shfl_xor_sync(0xffffffff, idx, o);
            if (pair_better(ov, oi, v, idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            sv[0] = v;
            si[0] = idx;
        }
    }
    __syncthreads();
    v = sv[0];
    idx = si[0];
}

// Stage 1 (k == 1): grid = (parts, rows), block = (256).
// Writes part_idx[r * parts + p], part_val[r * parts + p].
extern "C" __global__ void argmax_rows_stage1(unsigned int *part_idx, float *part_val,
                                              const float *x, unsigned int cols,
                                              unsigned int parts) {
    __shared__ float sv[32];
    __shared__ unsigned int si[32];
    const unsigned int p = blockIdx.x;
    const unsigned int r = blockIdx.y;
    const unsigned int chunk = (cols + parts - 1) / parts;
    const unsigned int c0 = p * chunk;
    const unsigned int c1 = min(c0 + chunk, cols);
    const float *row = x + (unsigned long long)r * cols;
    float bv = 0.0f;
    unsigned int bi = 0xffffffffu;
    for (unsigned int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        const float v = row[c];
        if (pair_better(v, c, bv, bi)) {
            bv = v;
            bi = c;
        }
    }
    block_argmax_pair(bv, bi, sv, si);
    if (threadIdx.x == 0) {
        const unsigned int o = r * parts + p;
        part_idx[o] = bi;
        part_val[o] = bv;
    }
}

// Stage 2 (k == 1): grid = (rows), block = (64 or 128).
// Packs [idx, float_bits(val)] into out_u32 (2 * rows u32 = 8 * rows bytes).
extern "C" __global__ void argmax_rows_stage2(unsigned int *out_u32, const unsigned int *part_idx,
                                              const float *part_val, unsigned int parts) {
    __shared__ float sv[32];
    __shared__ unsigned int si[32];
    const unsigned int r = blockIdx.x;
    const unsigned int base = r * parts;
    float bv = 0.0f;
    unsigned int bi = 0xffffffffu;
    for (unsigned int p = threadIdx.x; p < parts; p += blockDim.x) {
        const float v = part_val[base + p];
        const unsigned int i = part_idx[base + p];
        if (pair_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    block_argmax_pair(bv, bi, sv, si);
    if (threadIdx.x == 0) {
        out_u32[2 * r] = bi;
        out_u32[2 * r + 1] = __float_as_uint(bv);
    }
}

// Stage 1 (k <= 64): grid = (parts, rows), block = (256), chunk <= 4096 (<= 16 elems/thread).
extern "C" __global__ void topk_rows_stage1(unsigned int *part_idx, float *part_val,
                                            const float *x, unsigned int cols, unsigned int parts,
                                            unsigned int k) {
    __shared__ float sv[32];
    __shared__ unsigned int si[32];
    const unsigned int p = blockIdx.x;
    const unsigned int r = blockIdx.y;
    const unsigned int chunk = 4096;
    const unsigned int c0 = p * chunk;
    const unsigned int c1 = min(c0 + chunk, cols);
    const float *row = x + (unsigned long long)r * cols;
    float lv[16];
    unsigned int used = 0u;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const unsigned int c = c0 + threadIdx.x + (unsigned int)s * 256u;
        if (c < c1) {
            lv[s] = row[c];
        } else {
            lv[s] = 0.0f;
            used |= (1u << s);
        }
    }
    const unsigned int out_base = (r * parts + p) * k;
    for (unsigned int t = 0; t < k; ++t) {
        float bv = 0.0f;
        unsigned int bi = 0xffffffffu;
        int bs = -1;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            if ((used & (1u << s)) == 0u) {
                const unsigned int c = c0 + threadIdx.x + (unsigned int)s * 256u;
                if (pair_better(lv[s], c, bv, bi)) {
                    bv = lv[s];
                    bi = c;
                    bs = s;
                }
            }
        }
        float wv = bv;
        unsigned int wi = bi;
        block_argmax_pair(wv, wi, sv, si);
        if (bs >= 0 && bi == wi) used |= (1u << bs);
        if (threadIdx.x == 0) {
            part_idx[out_base + t] = wi;
            part_val[out_base + t] = wv;
        }
    }
}

// Stage 2 (k <= 64, parts * k <= 4096): grid = (rows), block = (256).
// Packs [idx, float_bits(val)] into out_u32 (2 * rows * k u32).
extern "C" __global__ void topk_rows_stage2(unsigned int *out_u32, const unsigned int *part_idx,
                                            const float *part_val, unsigned int n_cand,
                                            unsigned int k) {
    __shared__ float sv[32];
    __shared__ unsigned int si[32];
    const unsigned int r = blockIdx.x;
    const unsigned int in_base = r * n_cand;
    float lv[16];
    unsigned int li[16];
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const unsigned int c = threadIdx.x + (unsigned int)s * 256u;
        if (c < n_cand) {
            lv[s] = part_val[in_base + c];
            li[s] = part_idx[in_base + c];
        } else {
            lv[s] = 0.0f;
            li[s] = 0xffffffffu;
        }
    }
    const unsigned int out_base = r * k;
    for (unsigned int t = 0; t < k; ++t) {
        float bv = 0.0f;
        unsigned int bi = 0xffffffffu;
        int bs = -1;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            if (pair_better(lv[s], li[s], bv, bi)) {
                bv = lv[s];
                bi = li[s];
                bs = s;
            }
        }
        float wv = bv;
        unsigned int wi = bi;
        block_argmax_pair(wv, wi, sv, si);
        if (bs >= 0 && bi == wi) li[bs] = 0xffffffffu;
        if (threadIdx.x == 0) {
            out_u32[2 * (out_base + t)] = wi;
            out_u32[2 * (out_base + t) + 1] = __float_as_uint(wv);
        }
    }
}

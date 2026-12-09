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

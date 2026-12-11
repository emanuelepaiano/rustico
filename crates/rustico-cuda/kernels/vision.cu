// Vision transformer kernels (M15): the Qwen3-VL tower runs as f32 SGEMMs (cuBLAS) plus these.
#include <cuda_fp16.h>

#include "common.cuh"

// dst[i] (+)= float(src[i]); `ty`: 0 = f32, 1 = f16, 2 = bf16 (little endian, as in GGUF).
extern "C" __global__ void vit_convert(const unsigned char *src, int ty, float *dst,
                                       unsigned long long n, int add) {
    RUSTICO_FOR_EACH(i, n) {
        float v;
        if (ty == 0) {
            v = reinterpret_cast<const float *>(src)[i];
        } else if (ty == 1) {
            v = __half2float(reinterpret_cast<const __half *>(src)[i]);
        } else {
            unsigned int bits = ((unsigned int)reinterpret_cast<const unsigned short *>(src)[i]) << 16;
            v = __uint_as_float(bits);
        }
        dst[i] = add ? dst[i] + v : v;
    }
}

// y[r][c] += b[c]
extern "C" __global__ void vit_bias(float *y, const float *b, unsigned long long rows,
                                    unsigned int cols) {
    RUSTICO_FOR_EACH(i, rows * cols) { y[i] += b[i % cols]; }
}

// Exact GELU of ggml's tanh form, saturated like the CPU reference.
extern "C" __global__ void vit_gelu(float *x, unsigned long long n) {
    RUSTICO_FOR_EACH(i, n) {
        float v = x[i];
        if (v <= -10.0f) {
            x[i] = 0.0f;
        } else if (v < 10.0f) {
            x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
        }
    }
}

// LayerNorm of every row (one block per row): out = (x - mean) / sqrt(var + eps) · w + b.
extern "C" __global__ void vit_layernorm(const float *x, const float *w, const float *b,
                                         float *out, int e, float eps) {
    __shared__ float red[32];
    const float *xr = x + (unsigned long long)blockIdx.x * e;
    float *orow = out + (unsigned long long)blockIdx.x * e;
    float s = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / e;
    float q = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float d = xr[i] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(block_sum(q, red) / e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// Rotates the pairs (i, i + half) of the q and k heads of `qkv` rows [q | k | v]; `rope` holds
// (cos, sin) for each token and pair.
extern "C" __global__ void vit_rope(float *qkv, const float *rope, int n, int heads, int hd) {
    const int half = hd / 2;
    const unsigned long long total = (unsigned long long)n * 2 * heads * half;
    RUSTICO_FOR_EACH(idx, total) {
        const int i = idx % half;
        const unsigned long long r = idx / half;
        const int h = r % heads;
        const int part = (r / heads) % 2;
        const unsigned long long t = r / heads / 2;
        float *v = qkv + t * 3 * heads * hd + part * heads * hd + h * hd;
        const float cs = rope[(t * half + i) * 2], sn = rope[(t * half + i) * 2 + 1];
        const float a = v[i], c = v[i + half];
        v[i] = a * cs - c * sn;
        v[i + half] = a * sn + c * cs;
    }
}

// Full attention, one block per (query, head); the scores of the query live in shared memory.
// Dynamic shared memory: (hd + n + 32 + 256) floats. blockDim.x ≥ hd.
extern "C" __global__ void vit_attention(const float *qkv, float *out, int n, int heads, int hd,
                                         float scale) {
    extern __shared__ float sm[];
    float *q = sm, *sc = sm + hd, *red = sc + n, *part = red + 32;
    const int e = heads * hd, t = blockIdx.x, h = blockIdx.y;
    const unsigned long long stride = 3ull * e;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) q[i] = qkv[t * stride + h * hd + i];
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float *k = qkv + j * stride + e + h * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; i++) s = fmaf(q[i], k[i], s);
        s *= scale;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float p = expf(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = block_sum(sum, red);
    __syncthreads();
    // Weighted sum of the values: blockDim / hd groups of threads each take every G-th key.
    const int groups = blockDim.x / hd, d = threadIdx.x % hd, g = threadIdx.x / hd;
    float acc = 0.0f;
    if (g < groups) {
        for (int j = g; j < n; j += groups) acc = fmaf(sc[j], qkv[j * stride + 2ull * e + h * hd + d], acc);
        part[g * hd + d] = acc;
    }
    __syncthreads();
    if (threadIdx.x < hd) {
        float o = 0.0f;
        for (int k = 0; k < groups; k++) o += part[k * hd + threadIdx.x];
        out[(unsigned long long)t * e + h * hd + threadIdx.x] = o / sum;
    }
}

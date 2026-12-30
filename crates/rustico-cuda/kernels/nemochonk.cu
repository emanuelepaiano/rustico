// NemoChonk's operations (rustico-cpu `reference::nemochonk`), the same steps as the Vulkan and
// SYCL kernels. Every kernel takes its pointers first, then 32-bit words (floats as bits).
#include "common.cuh"

typedef unsigned int u32;
typedef unsigned char u8;

#define EACH(i, n) RUSTICO_FOR_EACH(i, n)

// every stream starts from the embedding
extern "C" __global__ void nc_stream_init(const float *x, float *s, u32 n, u32 ns) {
    EACH(i, (unsigned long long)n * ns) s[i] = x[i / ns];
}

extern "C" __global__ void nc_stream_read(const float *s, const float *w, float *x, u32 n, u32 ns) {
    EACH(i, n) {
        float sum = 0.0f;
        for (u32 k = 0; k < ns; k++) sum += s[i * ns + k] * w[k];
        x[i] = sum;
    }
}

// streams[i] = mix . streams[i] + write * u[i]
extern "C" __global__ void nc_stream_write(float *s, const float *m, const float *wr, const float *u,
                                           u32 n, u32 ns) {
    EACH(i, n) {
        float old[8];
        for (u32 k = 0; k < ns; k++) old[k] = s[i * ns + k];
        for (u32 k = 0; k < ns; k++) {
            float v = 0.0f;
            for (u32 t = 0; t < ns; t++) v += m[k * ns + t] * old[t];
            s[i * ns + k] = v + wr[k] * u[i];
        }
    }
}

extern "C" __global__ void nc_relu_sqr(float *x, u32 n, u32 limit_bits) {
    const float limit = __uint_as_float(limit_bits);
    EACH(i, n) {
        const float v = x[i];
        const float t = fmaxf(limit > 0.0f ? limit * tanhf(v / limit) : v, 0.0f);
        x[i] = t * t;
    }
}

extern "C" __global__ void nc_add(const float *a, const float *b, float *y, u32 n) {
    EACH(i, n) y[i] = a[i] + b[i];
}

// y = x / sqrt(mean(x^2) + eps) * w, a block per row
extern "C" __global__ void nc_rms_norm(const float *x, const float *w, float *y, u32 n, u32 eps_bits) {
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) s += x[base + i] * x[base + i];
    s = block_sum(s, red);
    const float scale = rsqrtf(s / (float)n + __uint_as_float(eps_bits));
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[base + i] = x[base + i] * scale * w[i];
}

// (x - mean) / sqrt(var + eps) * w + b, a block per row
extern "C" __global__ void nc_layer_norm(const float *x, const float *w, const float *b, float *y,
                                         u32 n, u32 eps_bits) {
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * n;
    float sum = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) sum += x[base + i];
    const float mean = block_sum(sum, red) / (float)n;
    float sq = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) sq += (x[base + i] - mean) * (x[base + i] - mean);
    const float scale = rsqrtf(block_sum(sq, red) / (float)n + __uint_as_float(eps_bits));
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[base + i] = (x[base + i] - mean) * scale * w[i] + b[i];
}

// ---- GDP: the channels are q (groups x n), then k and v (groups x steps x n / v).

#define GDP_DIMS u32 groups, u32 n, u32 v, u32 steps, u32 kernel, u32 tokens, u32 decay_bits, u32 eps_bits
#define NQ (groups * n)
#define NK (groups * steps * n)
#define NV (groups * steps * v)
#define CHANNELS (NQ + NK + NV)
#define INPUT(t, ch)                                   \
    ((ch) < NQ        ? q[(size_t)(t) * NQ + (ch)]     \
     : (ch) < NQ + NK ? k[(size_t)(t) * NK + (ch) - NQ] \
                      : val[(size_t)(t) * NV + (ch) - NQ - NK])

// causal convolution over the tokens, then SiLU
extern "C" __global__ void nc_gdp_conv(const float *q, const float *k, const float *val,
                                       const float *conv, const float *hist, float *mixed, GDP_DIMS) {
    const u32 k1 = kernel - 1;
    EACH(at_, (unsigned long long)tokens * CHANNELS) {
        const u32 t = (u32)(at_ / CHANNELS), ch = (u32)(at_ % CHANNELS);
        float sum = 0.0f;
        for (u32 i = 0; i < kernel; i++) {
            const int at = (int)t - (int)k1 + (int)i;
            const float x = at >= 0 ? INPUT(at, ch) : hist[ch * k1 + i + t];
            sum += x * conv[ch * kernel + i];
        }
        mixed[at_] = sum / (1.0f + expf(-sum));
    }
}

// the history the next call starts from (read before written: `at` never moves back)
extern "C" __global__ void nc_gdp_hist(const float *q, const float *k, const float *val, float *hist,
                                       GDP_DIMS) {
    const u32 k1 = kernel - 1;
    EACH(ch_, CHANNELS) {
        const u32 ch = (u32)ch_;
        float next[8];
        for (u32 i = 0; i < k1; i++) {
            const int at = (int)tokens - (int)k1 + (int)i;
            next[i] = at >= 0 ? INPUT(at, ch) : hist[ch * k1 + i + tokens];
        }
        for (u32 i = 0; i < k1; i++) hist[ch * k1 + i] = next[i];
    }
}

// L2 norm of every q and k: a warp per (step and group, token)
extern "C" __global__ void nc_gdp_norm(float *mixed, GDP_DIMS) {
    const u32 lane = threadIdx.x;
    float *x = mixed + (size_t)blockIdx.y * CHANNELS + (size_t)blockIdx.x * n;
    float sum = 0.0f;
    for (u32 i = lane; i < n; i += 32) sum += x[i] * x[i];
    const float scale = rsqrtf(warp_sum(sum) + 1e-6f);
    for (u32 i = lane; i < n; i += 32) x[i] *= scale;
}

// the recurrence: a warp per (group, row of the state), over the tokens in order
extern "C" __global__ void nc_gdp_rec(float *scratch, float *ssm, const float *alpha, const float *beta,
                                      const float *gate, const float *dt, const float *a, GDP_DIMS) {
    const u32 j = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const float decay_min = __uint_as_float(decay_bits);
    float *state = ssm + (size_t)h * n * n + (size_t)j * n;
    float s[4];
    for (u32 c = lane; c < n; c += 32) s[c / 32] = state[c];
    const float scale = rsqrtf((float)n);
    float *raw = scratch + (size_t)tokens * CHANNELS;
    for (u32 t = 0; t < tokens; t++) {
        const float *mt = scratch + (size_t)t * CHANNELS;
        const float x = alpha[t * groups + h] + dt[h];
        float g_log = (x > 20.0f ? x : log1pf(expf(x))) * a[h];
        if (decay_min < 0.0f) g_log = fminf(fmaxf(g_log, decay_min), 0.0f);
        const float decay = expf(g_log);
        for (u32 c = lane; c < n; c += 32) s[c / 32] *= decay;
        for (u32 step = 0; step < steps; step++) {
            const u32 at = step * groups + h;
            const float *key = mt + NQ + (size_t)at * n;
            const float b = 1.0f / (1.0f + expf(-beta[t * groups * steps + at]));
            float kv[4];
            float dot = 0.0f;
            for (u32 c = lane; c < n; c += 32) {
                kv[c / 32] = key[c];
                dot += s[c / 32] * kv[c / 32];
            }
            // a value narrower than the state: the rest is zero
            const float value = j < v ? mt[NQ + NK + (size_t)at * v + j] : 0.0f;
            const float delta = (value - warp_sum(dot)) * b;
            for (u32 c = lane; c < n; c += 32) s[c / 32] += kv[c / 32] * delta;
        }
        if (j < v) {
            const float *query = mt + (size_t)h * n;
            float dot = 0.0f;
            for (u32 c = lane; c < n; c += 32) dot += s[c / 32] * query[c];
            const float o = warp_sum(dot) * scale;
            if (lane == 0) {
                const size_t at = (size_t)t * groups * v + (size_t)h * v + j;
                raw[at] = o * (gate[at] / (1.0f + expf(-gate[at])));
            }
        }
    }
    for (u32 c = lane; c < n; c += 32) state[c] = s[c / 32];
}

// RMSNorm of every group's output: a warp per (group, token)
extern "C" __global__ void nc_gdp_rms(const float *scratch, const float *w, float *out, GDP_DIMS) {
    const u32 h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const size_t at = ((size_t)t * groups + h) * v;
    const float *raw = scratch + (size_t)tokens * CHANNELS + at;
    float sum = 0.0f;
    for (u32 i = lane; i < v; i += 32) sum += raw[i] * raw[i];
    const float scale = rsqrtf(warp_sum(sum) / (float)v + __uint_as_float(eps_bits));
    for (u32 i = lane; i < v; i += 32) out[at + i] = raw[i] * scale * w[h * v + i];
}

// ---- sparse attention

__device__ __forceinline__ float nc_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short nc_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// kv_ty: 0 = F32, 1 = F16, 2 = Q8_0 (34-byte blocks: f16 scale + 32 int8)
__device__ __forceinline__ float kv_read_elem(const u8 *base, u32 row, u32 col, u32 dim, u32 kv_ty) {
    if (kv_ty == 0u) {
        return ((const float *)base)[(size_t)row * dim + col];
    }
    if (kv_ty == 1u) {
        return nc_f16_to_f32(((const unsigned short *)base)[(size_t)row * dim + col]);
    }
    const size_t blk_idx = (size_t)row * (dim / 32u) + (col / 32u);
    const u8 *blk = base + blk_idx * 34u;
    const unsigned short h = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
    return nc_f16_to_f32(h) * (float)(signed char)blk[2u + (col & 31u)];
}

extern "C" __global__ void nc_kv_store_f16(const float *src, unsigned short *dst, u32 pos, u32 rows,
                                           u32 dim) {
    const size_t base = (size_t)pos * dim;
    EACH(i, (unsigned long long)rows * dim) {
        dst[base + i] = nc_f32_to_f16(src[i]);
    }
}

// 8 warps per block, 1 warp per 32-element Q8_0 block.
extern "C" __global__ void nc_kv_store_q8_0(const float *src, u8 *dst, u32 pos, u32 rows, u32 dim) {
    const u32 blocks_per_row = dim / 32u;
    const u32 total_blocks = rows * blocks_per_row;
    const u32 b = blockIdx.x * 8u + threadIdx.x / 32u;
    const u32 lane = threadIdx.x % 32u;
    if (b >= total_blocks) return;
    const float v = src[(size_t)b * 32u + lane];
    const float amax = warp_max(fabsf(v));
    const unsigned short h = nc_f32_to_f16(amax / 127.0f);
    const float d = nc_f16_to_f32(h);
    u8 *blk = dst + ((size_t)pos * blocks_per_row + b) * 34u;
    if (lane == 0u) {
        blk[0] = (u8)(h & 0xFFu);
        blk[1] = (u8)(h >> 8);
    }
    blk[2u + lane] = (u8)(d == 0.0f ? 0 : (signed char)rintf(v * (127.0f / amax)));
}

// score[c] = sum_h max(0, q_h . k_c) * w_h / sqrt(dim * heads), a warp per cell
extern "C" __global__ void nc_mqa_index(const float *q, const float *w, const float *index, float *score,
                                        u32 heads, u32 dim) {
    const u32 cell = blockIdx.x, lane = threadIdx.x;
    const float scale = rsqrtf((float)(dim * heads));
    float sum = 0.0f;
    for (u32 h = 0; h < heads; h++) {
        float d = 0.0f;
        for (u32 i = lane; i < dim; i += 32) d += q[h * dim + i] * index[(size_t)cell * dim + i];
        sum += fmaxf(warp_sum(d), 0.0f) * (w[h] * scale);
    }
    if (lane == 0) score[cell] = sum;
}

extern "C" __global__ void nc_mqa_index_kv(const float *q, const float *w, const u8 *index, float *score,
                                           u32 heads, u32 dim, u32 index_ty) {
    const u32 cell = blockIdx.x, lane = threadIdx.x;
    const float scale = rsqrtf((float)(dim * heads));
    float sum = 0.0f;
    for (u32 h = 0; h < heads; h++) {
        float d = 0.0f;
        for (u32 i = lane; i < dim; i += 32) d += q[h * dim + i] * kv_read_elem(index, cell, i, dim, index_ty);
        sum += fmaxf(warp_sum(d), 0.0f) * (w[h] * scale);
    }
    if (lane == 0) score[cell] = sum;
}

// a warp per (cell, head)
extern "C" __global__ void nc_mqa_logits(const float *q, const float *keys, const u32 *ids, float *s,
                                         u32 n, u32 dim) {
    const u32 i = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const float *k = keys + (size_t)ids[i] * dim;
    float d = 0.0f;
    for (u32 c = lane; c < dim; c += 32) d += q[h * dim + c] * k[c];
    d = warp_sum(d);
    if (lane == 0) s[(size_t)h * n + i] = d / sqrtf((float)dim);
}

extern "C" __global__ void nc_mqa_logits_kv(const float *q, const u8 *keys, const u32 *ids, float *s,
                                            u32 n, u32 dim, u32 k_ty, u32 dense) {
    const u32 i = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const u32 row = dense ? i : ids[i];
    float d = 0.0f;
    for (u32 c = lane; c < dim; c += 32) d += q[h * dim + c] * kv_read_elem(keys, row, c, dim, k_ty);
    d = warp_sum(d);
    if (lane == 0) s[(size_t)h * n + i] = d / sqrtf((float)dim);
}

// softmax of every head, in place
extern "C" __global__ void nc_mqa_softmax(float *s, u32 n) {
    __shared__ float red[32];
    float *l = s + (size_t)blockIdx.x * n;
    float m = -3.402823e38f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, l[i]);
    m = block_max(m, red);
    float sum = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        l[i] = expf(l[i] - m);
        sum += l[i];
    }
    sum = block_sum(sum, red);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) l[i] /= sum;
}

// a thread per column of every head's value
extern "C" __global__ void nc_mqa_values(const float *values, const u32 *ids, const float *s, float *out,
                                         u32 n, u32 dim, u32 heads) {
    EACH(at, (unsigned long long)heads * dim) {
        const u32 h = (u32)(at / dim), j = (u32)(at % dim);
        float sum = 0.0f;
        for (u32 i = 0; i < n; i++) sum += s[(size_t)h * n + i] * values[(size_t)ids[i] * dim + j];
        out[at] = sum;
    }
}

extern "C" __global__ void nc_mqa_values_kv(const u8 *values, const u32 *ids, const float *s, float *out,
                                            u32 n, u32 dim, u32 heads, u32 v_ty, u32 dense) {
    EACH(at, (unsigned long long)heads * dim) {
        const u32 h = (u32)(at / dim), j = (u32)(at % dim);
        float sum = 0.0f;
        for (u32 i = 0; i < n; i++) {
            const u32 row = dense ? i : ids[i];
            sum += s[(size_t)h * n + i] * kv_read_elem(values, row, j, dim, v_ty);
        }
        out[at] = sum;
    }
}

// ---- MXFP4 latent experts

// Q8_0 of blocks of 32 values, a warp each: d = f16(amax / 127), nearest, ties to even.
__device__ __forceinline__ float f16_round(float v) {
    if (v < 6.103515625e-05f) return rintf(v * 16777216.0f) / 16777216.0f;
    const u32 b = __float_as_uint(v), r = b & 0x1FFFu;
    u32 t = b >> 13;
    if (r > 0x1000u || (r == 0x1000u && (t & 1u) != 0u)) t++;
    return __uint_as_float(t << 13);
}

// `q_off` in bytes of the scratch, `d_off` in floats; 8 warps a block
extern "C" __global__ void nc_mxfp4_quant(const float *x, float *scratch, u32 count, u32 q_off, u32 d_off) {
    const u32 b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= count) return;
    const float v = x[(size_t)b * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const float scale = f16_round(amax / 127.0f);
    // a scale that rounds to zero zeroes the block
    signed char *q = (signed char *)scratch + q_off;
    q[(size_t)b * 32 + lane] = scale == 0.0f ? 0 : (signed char)rintf(v * (127.0f / amax));
    if (lane == 0) scratch[d_off + b] = scale;
}

__device__ __forceinline__ u32 ldw(const u32 *w, size_t off) {
    const u32 a = w[off >> 2], s = (u32)(off & 3) * 8;
    return s == 0 ? a : (a >> s) | (w[(off >> 2) + 1] << (32 - s));
}

// Four E2M1 codes (one per byte, 0..15) to twice their values, as int8 in the same bytes.
__device__ __forceinline__ u32 e2m1(u32 codes) {
    const u32 m = codes & 0x07070707u;
    const u32 ge5 = (((m + 0x03030303u) & 0x08080808u) >> 3) * 0xFFu;
    const u32 eq7 = ((m + 0x01010101u) & 0x08080808u) >> 2;
    const u32 mag = m + (m & 0x03030303u & ge5) + eq7;
    const u32 nz = ((mag + 0x7F7F7F7Fu) & 0x80808080u) >> 7;
    const u32 neg = (((codes >> 3) & 0x01010101u) & nz) * 0xFFu;
    return (mag ^ neg) + (neg & 0x01010101u);
}

__device__ __forceinline__ int dot4(u32 a, u32 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a((int)a, (int)b, 0);
#else
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; i += 8) sum += (int)(signed char)(a >> i) * (int)(signed char)(b >> i);
    return sum;
#endif
}

__device__ __forceinline__ float half_scale(u32 e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

// Row r of the expert of pair p against a q8 vector: a warp per (row, pair), 8 rows a block, a
// lane per weight block. The up projection reads the token's vector, the down one the pair's own,
// and only the up one applies the squared ReLU.
extern "C" __global__ void nc_mxfp4_mv(const u32 *w, const u32 *pairs, const float *scratch, float *y,
                                       u32 rows, u32 blocks, u32 q_off, u32 d_off, u32 down,
                                       u32 limit_bits) {
    const u32 r = blockIdx.x * 8 + threadIdx.x / 32, pr = blockIdx.y, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const float limit = __uint_as_float(limit_bits);
    const size_t row = ((size_t)pairs[2 * pr] * rows + r) * blocks * 17;
    const size_t x0 = (size_t)(down ? pr : pairs[2 * pr + 1]) * blocks;
    const u32 *q = (const u32 *)scratch + q_off;
    float acc = 0.0f;
    for (u32 b = lane; b < blocks; b += 32) {
        const float db = scratch[d_off + x0 + b];
        if (db == 0.0f) continue;
        const size_t o = row + (size_t)b * 17, qb = (x0 + b) * 8;
        int sum = 0;
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            const u32 c = ldw(w, o + 1 + 4 * i);
            sum += dot4(e2m1(c & 0x0F0F0F0Fu), q[qb + i]);
            sum += dot4(e2m1((c >> 4) & 0x0F0F0F0Fu), q[qb + 4 + i]);
        }
        acc += (float)sum * (half_scale((w[o >> 2] >> ((o & 3) * 8)) & 255u) * db);
    }
    float s = warp_sum(acc);
    if (!down) {
        s = s <= 0.0f ? 0.0f : (limit > 0.0f ? limit * tanhf(s / limit) : s);
        s = s * s;
    }
    if (lane == 0) y[(size_t)pr * rows + r] = s;
}

// Grouped multi-token MXFP4 matvec (up to 8 tokens sharing an expert per group).
// Each group entry in `groups` packs 18 u32s: [expert, count (1..=8), tok0..tok7, p0..p7].
// Decodes each 17-byte MXFP4 weight block ONCE and multiplies all `count` tokens in registers
// via hardware `__dp4a`, skipping blocks where every token in the group has `d == 0.0f` (ReLU^2).
extern "C" __global__ void nc_mxfp4_mv_grouped(const u32 *w, const u32 *groups, const float *scratch,
                                               float *y, u32 rows, u32 blocks, u32 q_off, u32 d_off,
                                               u32 down, u32 limit_bits) {
    const u32 r = blockIdx.x * 8 + threadIdx.x / 32, gi = blockIdx.y, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const u32 *grp = groups + (size_t)gi * 18;
    const u32 expert = grp[0];
    const u32 cnt = grp[1];
    u32 x_ids[8], p_ids[8];
    for (u32 k = 0; k < cnt; k++) {
        x_ids[k] = down ? grp[10 + k] : grp[2 + k];
        p_ids[k] = grp[10 + k];
    }
    const float limit = __uint_as_float(limit_bits);
    const size_t row = ((size_t)expert * rows + r) * blocks * 17;
    const u32 *q = (const u32 *)scratch + q_off;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (u32 b = lane; b < blocks; b += 32) {
        bool any_nz = false;
        for (u32 k = 0; k < cnt; k++) any_nz |= (scratch[d_off + (size_t)x_ids[k] * blocks + b] != 0.0f);
        if (!any_nz) continue;
        const size_t o = row + (size_t)b * 17;
        const float hs = half_scale((w[o >> 2] >> ((o & 3) * 8)) & 255u);
        u32 wlo[4], whi[4];
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
            const u32 c = ldw(w, o + 1 + 4 * i);
            wlo[i] = e2m1(c & 0x0F0F0F0Fu);
            whi[i] = e2m1((c >> 4) & 0x0F0F0F0Fu);
        }
        for (u32 k = 0; k < cnt; k++) {
            const size_t xb = (size_t)x_ids[k] * blocks + b;
            const float db = scratch[d_off + xb];
            if (db == 0.0f) continue;
            const u32 *qk = q + xb * 8;
            int sum = 0;
#pragma unroll
            for (u32 i = 0; i < 4; i++) {
                sum += dot4(wlo[i], qk[i]);
                sum += dot4(whi[i], qk[4 + i]);
            }
            acc[k] += (float)sum * (hs * db);
        }
    }
    for (u32 k = 0; k < cnt; k++) {
        float s = warp_sum(acc[k]);
        if (!down) {
            s = s <= 0.0f ? 0.0f : (limit > 0.0f ? limit * tanhf(s / limit) : s);
            s = s * s;
        }
        if (lane == 0) y[(size_t)p_ids[k] * rows + r] = s;
    }
}

// Device-side argmax for `rows` rows of `cols` f32 logits (1 block of 256 threads per row).
// Ties broken by lower column index, matching host `total_cmp`.
extern "C" __global__ void nc_argmax_rows(const float *x, u32 *out_ids, u32 cols) {
    __shared__ float sval[8];
    __shared__ u32 sidx[8];
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5;
    const float *r = x + (size_t)row * cols;
    float best_v = -3.402823466e38f;
    u32 best_i = 0u;
    for (u32 c = tid; c < cols; c += blockDim.x) {
        const float v = r[c];
        if (v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const u32 oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sval[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        const u32 nwarps = blockDim.x >> 5;
        best_v = lane < nwarps ? sval[lane] : -3.402823466e38f;
        best_i = lane < nwarps ? sidx[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const u32 oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[row] = best_i;
    }
}

// Residual steering for interleaved NemoChonk streams (`streams[tok, e, s]`, ns contiguous).
// mode == 0: Add (`streams[tok, i, s] += scale * dir[i]`).
// mode == 1: Project (`streams[tok, :, s] -= scale * dot(streams[tok, :, s], dir) * dir`).
// Grid: `t * ns` blocks of 256 threads.
extern "C" __global__ void nc_steer_streams(float *streams, const float *dir, u32 scale_bits,
                                            u32 mode, u32 e, u32 ns) {
    __shared__ float red[32];
    const float scale = __uint_as_float(scale_bits);
    if (scale == 0.0f) return;
    const u32 g = blockIdx.x;
    const u32 tok = g / ns;
    const u32 s = g % ns;
    float *base = streams + ((size_t)tok * e * ns) + s;
    if (mode == 0u) {
        for (u32 i = threadIdx.x; i < e; i += blockDim.x) {
            base[(size_t)i * ns] += scale * dir[i];
        }
        return;
    }
    float acc = 0.0f;
    for (u32 i = threadIdx.x; i < e; i += blockDim.x) {
        acc += base[(size_t)i * ns] * dir[i];
    }
    const float k = scale * block_sum(acc, red);
    for (u32 i = threadIdx.x; i < e; i += blockDim.x) {
        base[(size_t)i * ns] -= k * dir[i];
    }
}

// Residual steering for contiguous rows (`x[row, i]`, used by qwen4exp / universal models on CUDA).
// Grid: `n_rows` blocks of 256 threads.
extern "C" __global__ void nc_steer_rows(float *x, const float *dir, u32 scale_bits, u32 mode, u32 e) {
    __shared__ float red[32];
    const float scale = __uint_as_float(scale_bits);
    if (scale == 0.0f) return;
    float *row = x + (size_t)blockIdx.x * e;
    if (mode == 0u) {
        for (u32 i = threadIdx.x; i < e; i += blockDim.x) row[i] += scale * dir[i];
        return;
    }
    float acc = 0.0f;
    for (u32 i = threadIdx.x; i < e; i += blockDim.x) acc += row[i] * dir[i];
    const float k = scale * block_sum(acc, red);
    for (u32 i = threadIdx.x; i < e; i += blockDim.x) row[i] -= k * dir[i];
}

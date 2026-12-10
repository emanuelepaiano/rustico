// Kernels of the qwen4exp blocks: hyper-connections, Gated DeltaNet, sparse attention (QSA), MoE
// gather/combine and Engram. Each mirrors a function of the f32 reference in
// `crates/rustico-cpu/src/reference/` (named in the comments), itself a port of llama.cpp
// `src/models/qwen4exp.cpp` and of the ggml CPU ops (MIT, commit 5c28615b8). The DeltaNet
// recurrence follows the structure of ggml-cuda `gated_delta_net.cu` (one warp per state row,
// the state kept in registers across the tokens of a batch).
#include "common.cuh"

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }
#define NEG_INF __int_as_float(0xff800000)

// Sum of `v` over the block into every thread (blockDim.x a multiple of 32).
__device__ __forceinline__ float bsum(float v) {
    __shared__ float scratch[32];
    return block_sum(v, scratch);
}

// ---- hyper-connections (reference/hc.rs) -------------------------------------------------------

// res[t][s][c] = x[t][c] (hc::init)
extern "C" __global__ void hc_repeat(float *res, const float *x, unsigned int n_embd,
                                     unsigned int count, unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long t = i / ((unsigned long long)count * n_embd);
        res[i] = x[t * n_embd + i % n_embd];
    }
}

// After the down projection (`lo`: n × rows): scaled by 1/count; the first `low_rank` values go
// through SiLU into `act` (n × low_rank), the rest (inject rows) into `inject` (n × count).
extern "C" __global__ void hc_post_down(float *act, float *inject, const float *lo,
                                        unsigned int rows, unsigned int low_rank,
                                        unsigned int count, float inv, unsigned int n) {
    const unsigned long long total = (unsigned long long)n * rows;
    RUSTICO_FOR_EACH(i, total) {
        const unsigned int t = i / rows, r = i % rows;
        const float v = lo[i] * inv;
        if (r < low_rank)
            act[(unsigned long long)t * low_rank + r] = siluf_(v);
        else if (inject)
            inject[(unsigned long long)t * count + (r - low_rank)] = v;
    }
}

// y[t][c] = (Σ_s xn[t][s][c]·σ(gate[t][s][c])) / count, streams added in order (hc::gated_mean)
extern "C" __global__ void hc_gated_mean(float *y, const float *xn, const float *gate,
                                         unsigned int n_embd, unsigned int count,
                                         unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long t = i / n_embd, c = i % n_embd;
        const unsigned long long base = t * count * n_embd + c;
        float acc = 0.0f;
        for (unsigned int s = 0; s < count; ++s) {
            const unsigned long long j = base + (unsigned long long)s * n_embd;
            const float v = xn[j] * sigmoidf_(gate[j]);
            acc = s == 0 ? v : acc + v;
        }
        y[i] = acc * (1.0f / count);
    }
}

// res[t][s][c] += out[t][c] · 2σ(inject[t][s]) (hc::combine)
extern "C" __global__ void hc_combine(float *res, const float *out, const float *inject,
                                      unsigned int n_embd, unsigned int count,
                                      unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long ts = i / n_embd, t = ts / count;
        res[i] += out[t * n_embd + i % n_embd] * (2.0f * sigmoidf_(inject[ts]));
    }
}

// ---- Gated DeltaNet (reference/deltanet.rs) ----------------------------------------------------

#define DN_MAX_KERNEL 8

// Causal depthwise conv + SiLU over n consecutive tokens (deltanet::conv_step): one thread per
// channel; `qkv` rows have `stride` values (the q|k|v channels first), `state` holds the last
// kernel − 1 inputs per channel, oldest first, and is advanced.
extern "C" __global__ void dn_conv(float *out, float *state, const float *qkv, const float *w,
                                   unsigned int ch, unsigned int stride, unsigned int kernel,
                                   unsigned int n) {
    RUSTICO_FOR_EACH(c, ch) {
        const unsigned int k1 = kernel - 1;
        float st[DN_MAX_KERNEL];
        float wc[DN_MAX_KERNEL];
        for (unsigned int i = 0; i < k1; ++i) st[i] = state[c * k1 + i];
        for (unsigned int i = 0; i < kernel; ++i) wc[i] = w[c * kernel + i];
        for (unsigned int t = 0; t < n; ++t) {
            const float x = qkv[(unsigned long long)t * stride + c];
            float sum = 0.0f;
            for (unsigned int i = 0; i < k1; ++i) sum += st[i] * wc[i];
            sum += x * wc[k1];
            out[(unsigned long long)t * ch + c] = siluf_(sum);
            for (unsigned int i = 0; i + 1 < k1; ++i) st[i] = st[i + 1];
            if (k1 > 0) st[k1 - 1] = x;
        }
        for (unsigned int i = 0; i < k1; ++i) state[c * k1 + i] = st[i];
    }
}

// L2 norm in place of the first `heads` heads of each row (`stride` values per token):
// rms_norm(eps / hd) then × 1/√hd (deltanet::l2_norm). Block per (head, token).
extern "C" __global__ void dn_l2_norm(float *x, unsigned int head_dim, unsigned int stride,
                                      float eps) {
    float *h = x + (unsigned long long)blockIdx.y * stride + (unsigned long long)blockIdx.x * head_dim;
    float s = 0.0f;
    for (unsigned int i = threadIdx.x; i < head_dim; i += blockDim.x) s += h[i] * h[i];
    s = bsum(s);
    const float n = (float)head_dim;
    const float scale = 1.0f / sqrtf(s / n + eps / n);
    const float inv = 1.0f / sqrtf(n);
    for (unsigned int i = threadIdx.x; i < head_dim; i += blockDim.x) h[i] = h[i] * scale * inv;
}

// g = softplus(a + dt_bias)·A, β = σ(b) per (token, V head) from `ba` (n × 2·nv) (gate_beta)
extern "C" __global__ void dn_gate_beta(float *g, float *beta, const float *ba,
                                        const float *dt_bias, const float *a, unsigned int nv,
                                        unsigned int n) {
    const unsigned long long total = (unsigned long long)n * nv;
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long t = i / nv;
        const unsigned int h = i % nv;
        beta[i] = sigmoidf_(ba[t * 2 * nv + h]);
        const float x = ba[t * 2 * nv + nv + h] + dt_bias[h];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        g[i] = sp * a[h];
    }
}

#define DN_ROWS 4        // warps (state rows) per block
#define DN_MAX_PER_LANE 8  // head_dim ≤ 256

// The delta rule over n consecutive tokens (deltanet::delta_step). State of V head h:
// m[j·hd + i] = S[i][j]; row j only ever meets k and q, so one warp owns it for the whole batch,
// in registers (lane l holds elements l, l + 32, …). `conv` rows (`ch` values) hold q | k | v
// after the conv and the L2 norm; `out` is n × nv·hd.
extern "C" __global__ void dn_delta(float *out, float *ssm, const float *conv, const float *g,
                                    const float *beta, unsigned int nk, unsigned int nv,
                                    unsigned int hd, unsigned int ch, unsigned int n) {
    const unsigned int h = blockIdx.x;
    const unsigned int j = blockIdx.y * DN_ROWS + threadIdx.y;
    if (j >= hd) return;
    const unsigned int lane = threadIdx.x, per = hd / 32;
    const unsigned int kh = h % nk, qk = nk * hd;
    float *row = ssm + (unsigned long long)h * hd * hd + (unsigned long long)j * hd;
    float m[DN_MAX_PER_LANE];
#pragma unroll
    for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
        if (e < per) m[e] = row[lane + 32 * e];
    const float scale = 1.0f / sqrtf((float)hd);
    for (unsigned int t = 0; t < n; ++t) {
        const float *ct = conv + (unsigned long long)t * ch;
        const float *q = ct + kh * hd, *k = ct + qk + kh * hd;
        const float v = ct[2 * qk + h * hd + j];
        const float decay = expf(g[(unsigned long long)t * nv + h]);
        const float b = beta[(unsigned long long)t * nv + h];
        float kv[DN_MAX_PER_LANE];
        float s = 0.0f;
#pragma unroll
        for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
            if (e < per) {
                m[e] *= decay;
                kv[e] = k[lane + 32 * e];
                s += m[e] * kv[e];
            }
        s = warp_sum(s);
        const float delta = (v - s) * b;
        float o = 0.0f;
#pragma unroll
        for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
            if (e < per) {
                m[e] += kv[e] * delta;
                o += m[e] * q[lane + 32 * e];
            }
        o = warp_sum(o);
        if (lane == 0) out[(unsigned long long)t * nv * hd + h * hd + j] = o * scale;
    }
#pragma unroll
    for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
        if (e < per) row[lane + 32 * e] = m[e];
}

// Per-head RMSNorm of o times σ(z) (deltanet::norm_gated); z at `zoff` in the `stride`-wide
// rows of the projection. Block per (head, token).
extern "C" __global__ void dn_norm_gated(float *y, const float *o, const float *proj,
                                         const float *norm, unsigned int hd, unsigned int nv,
                                         unsigned int zoff, unsigned int stride, float eps) {
    const unsigned long long t = blockIdx.y;
    const unsigned int h = blockIdx.x;
    const float *oh = o + t * nv * hd + h * hd;
    const float *zh = proj + t * stride + zoff + h * hd;
    float *yh = y + t * nv * hd + h * hd;
    float s = 0.0f;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) s += oh[i] * oh[i];
    s = bsum(s);
    const float scale = 1.0f / sqrtf(s / hd + eps);
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x)
        yh[i] = oh[i] * scale * norm[i] * sigmoidf_(zh[i]);
}

// ---- sparse attention (reference/qsa.rs) -------------------------------------------------------

// Splits the fused projection (per head: query | gate) into the RMS-normed query and the gate.
// Block per (head, token).
extern "C" __global__ void qsa_split_q(float *q, float *gate, const float *qg, const float *w,
                                       unsigned int hd, unsigned int nh, float eps) {
    const unsigned long long t = blockIdx.y;
    const unsigned int h = blockIdx.x;
    const float *src = qg + t * nh * 2 * hd + (unsigned long long)h * 2 * hd;
    float *qh = q + t * nh * hd + h * hd;
    float *gh = gate + t * nh * hd + h * hd;
    float s = 0.0f;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) s += src[i] * src[i];
    s = bsum(s);
    const float scale = 1.0f / sqrtf(s / hd + eps);
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
        qh[i] = src[i] * scale * w[i];
        gh[i] = src[hd + i];
    }
}

// Pooled key of block b0 + blockIdx.x: mean of its `kpool` raw keys (added in order, then
// scaled), RMSNorm with `w` (qsa::pool_key, before the RoPE).
extern "C" __global__ void qsa_pool(float *out, const float *raw, const float *w,
                                    unsigned int ihd, unsigned int kpool, unsigned int b0,
                                    float eps) {
    const unsigned long long b = b0 + blockIdx.x;
    const float *r = raw + b * kpool * ihd;
    float *o = out + (unsigned long long)blockIdx.x * ihd;
    const float inv = 1.0f / kpool;
    float ss = 0.0f;
    for (unsigned int i = threadIdx.x; i < ihd; i += blockDim.x) {
        float s = r[i];
        for (unsigned int m = 1; m < kpool; ++m) s += r[(unsigned long long)m * ihd + i];
        s *= inv;
        o[i] = s;
        ss += s * s;
    }
    ss = bsum(ss);
    const float scale = 1.0f / sqrtf(ss / ihd + eps);
    for (unsigned int i = threadIdx.x; i < ihd; i += blockDim.x) o[i] = o[i] * scale * w[i];
}

// scores[t][b] = Σ_h relu(q_h · pooled_b) / √ihd for the blocks visible at position pos0 + t
// (−∞ for the others) (qsa::block_scores). One warp per (block, token); blockDim (32, 8).
extern "C" __global__ void qsa_scores(float *scores, const float *iq, const float *pooled,
                                      unsigned int nih, unsigned int ihd, unsigned int nblk,
                                      unsigned int pos0, unsigned int kpool) {
    const unsigned int b = blockIdx.x * blockDim.y + threadIdx.y;
    const unsigned int t = blockIdx.y;
    if (b >= nblk) return;
    const unsigned int visible = (pos0 + t + 1) / kpool;
    float score = NEG_INF;
    if (b < visible) {
        const float *k = pooled + (unsigned long long)b * ihd;
        const float *q = iq + (unsigned long long)t * nih * ihd;
        const float w = 1.0f / sqrtf((float)ihd);
        score = 0.0f;
        for (unsigned int h = 0; h < nih; ++h) {
            float d = 0.0f;
            for (unsigned int i = threadIdx.x; i < ihd; i += 32) d += q[h * ihd + i] * k[i];
            d = warp_sum(d);
            score += fmaxf(d, 0.0f) * w;
        }
    }
    if (threadIdx.x == 0) scores[(unsigned long long)t * nblk + b] = score;
}

// Block selection of token t (block t, 1024 threads), qsa::select_positions on the GPU: the
// n_top blocks of highest score among the (pos0 + t + 1) / kp visible ones (all of them when
// fewer; ties to the lower block, as the host sort), expanded to their kp cells in block order,
// then the positions of the incomplete block. Radix select on order-preserving keys (4 passes of
// 8 bits), then an ordered compaction.
__device__ __forceinline__ unsigned int sel_key(float f) {
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive prefix sum of v over the block (blockDim.x a multiple of 32, ≤ 1024); *total ← sum.
__device__ __forceinline__ unsigned int block_scan(unsigned int v, unsigned int *ws,
                                                   unsigned int *total) {
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    unsigned int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        unsigned int w = lane < nw ? ws[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < nw) ws[lane] = w;
    }
    __syncthreads();
    *total = ws[nw - 1];
    return x - v + (warp > 0 ? ws[warp - 1] : 0);
}

extern "C" __global__ void qsa_select(int *cells, unsigned int *counts, const float *scores,
                                      unsigned int nblk, unsigned int pos0, unsigned int kp,
                                      unsigned int n_top, unsigned int stride) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int ws[32];
    __shared__ unsigned int sh_prefix, sh_k;
    const unsigned int t = blockIdx.x, p = pos0 + t;
    const unsigned int visible = (p + 1) / kp;
    const float *sc = scores + (unsigned long long)t * nblk;
    int *out = cells + (unsigned long long)t * stride;
    unsigned int thr = 0, k_eq = 0;
    const bool all = visible <= n_top;
    if (!all) {
        unsigned int prefix = 0, mask = 0, k = n_top;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (unsigned int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            for (unsigned int b = threadIdx.x; b < visible; b += blockDim.x) {
                const unsigned int key = sel_key(sc[b]);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned int cum = 0, d = 255;
                for (;; --d) {
                    if (cum + hist[d] >= k || d == 0) break;
                    cum += hist[d];
                }
                sh_k = k - cum;
                sh_prefix = prefix | (d << shift);
            }
            __syncthreads();
            k = sh_k;
            prefix = sh_prefix;
            mask |= 255u << shift;
            __syncthreads();
        }
        thr = prefix;
        k_eq = k;  // elements equal to thr to keep, the lowest blocks first
    }
    unsigned int base = 0, eq_seen = 0;
    for (unsigned int b0 = 0; b0 < visible; b0 += blockDim.x) {
        const unsigned int b = b0 + threadIdx.x;
        unsigned int key = 0;
        if (b < visible) key = sel_key(sc[b]);
        const bool in = b < visible;
        const unsigned int eq = (!all && in && key == thr) ? 1u : 0u;
        unsigned int eq_tot;
        const unsigned int eq_pre = block_scan(eq, ws, &eq_tot);
        const bool sel = in && (all || key > thr || (eq && eq_seen + eq_pre < k_eq));
        unsigned int sel_tot;
        const unsigned int pos = block_scan(sel ? 1u : 0u, ws, &sel_tot);
        if (sel)
            for (unsigned int j = 0; j < kp; ++j) out[(base + pos) * kp + j] = (int)(b * kp + j);
        base += sel_tot;
        eq_seen += eq_tot;
    }
    const unsigned int n_tail = (p + 1) % kp;
    for (unsigned int j = threadIdx.x; j < n_tail; j += blockDim.x) out[base * kp + j] = (int)(p - j);
    if (threadIdx.x == 0) counts[t] = base * kp + n_tail;
}

// ---- KV cache storage: f32, f16 or q8_0 rows (GGUF layouts) ---------------------------------

typedef unsigned char kv_u8;
#define KV_F32 0
#define KV_F16 1
#define KV_Q8_0 2

__device__ __forceinline__ float kv_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short kv_f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Value i of cache row p (rows of `rb` bytes).
template <int T>
__device__ __forceinline__ float kv_at(const kv_u8 *c, unsigned long long rb, unsigned long long p,
                                       unsigned int i) {
    const kv_u8 *r = c + p * rb;
    if (T == KV_F32) return ((const float *)r)[i];
    if (T == KV_F16) return kv_h2f(((const unsigned short *)r)[i]);
    const kv_u8 *b = r + (i / 32) * 34;  // block_q8_0: f16 d, 32 int8
    return kv_h2f(*(const unsigned short *)b) * (float)(signed char)b[2 + i % 32];
}

// x (total f32, row-major rows of a multiple of 32) → f16 cache rows at dst.
extern "C" __global__ void kv_store_f16(kv_u8 *dst, const float *x, unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) { ((unsigned short *)dst)[i] = kv_f2h(x[i]); }
}

// x → q8_0 blocks as ggml `quantize_row_q8_0_ref`: d = amax / 127, q = round(x / d). One thread
// per value, a warp per block, grid-stride (total and the stride are multiples of 32, so warps
// are whole or absent in every step).
extern "C" __global__ void kv_store_q8_0(kv_u8 *dst, const float *x, unsigned long long total) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const float v = x[i];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        kv_u8 *b = dst + (i / 32) * 34;
        b[2 + i % 32] = (kv_u8)(signed char)roundf(v * id);
        if (i % 32 == 0) *(unsigned short *)b = kv_f2h(d);
    }
}

// GQA softmax attention of token t, head h (block (h, t)) over its cells, times σ(gate)
// (qsa::attend). Dense (`cells` null): positions 0 ..= pos0 + t; otherwise the `ncells[t]`
// positions at `cells + t·cell_stride`. Dynamic shared memory: hd + max cells floats.
// K and V cache rows are of type KT / VT (`krb` / `vrb` bytes per position).
template <int KT, int VT>
__device__ void qsa_attend_impl(float *out, const float *q, const float *gate, const kv_u8 *kc,
                                const kv_u8 *vc, const int *cells, const unsigned int *ncells,
                                unsigned int cell_stride, unsigned int pos0, unsigned int nh,
                                unsigned int nkv, unsigned int hd, unsigned long long krb,
                                unsigned long long vrb) {
    extern __shared__ float sm[];
    float *qs = sm, *lg = sm + hd;
    const unsigned int h = blockIdx.x, t = blockIdx.y;
    const unsigned int kvh = h / (nh / nkv);
    const unsigned int nc = cells ? ncells[t] : pos0 + t + 1;
    const int *ct = cells ? cells + (unsigned long long)t * cell_stride : nullptr;
    const unsigned long long qoff = (unsigned long long)t * nh * hd + h * hd;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[qoff + i];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)hd);
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    for (unsigned int c = warp; c < nc; c += nw) {
        const unsigned long long p = ct ? (unsigned long long)ct[c] : c;
        float d = 0.0f;
        for (unsigned int i = lane; i < hd; i += 32) d += qs[i] * kv_at<KT>(kc, krb, p, kvh * hd + i);
        d = warp_sum(d);
        if (lane == 0) lg[c] = d * scale;
    }
    __syncthreads();
    float mx = NEG_INF;
    for (unsigned int c = threadIdx.x; c < nc; c += blockDim.x) mx = fmaxf(mx, lg[c]);
    __shared__ float scratch[32];
    mx = block_max(mx, scratch);
    float sum = 0.0f;
    for (unsigned int c = threadIdx.x; c < nc; c += blockDim.x) {
        const float e = expf(lg[c] - mx);
        lg[c] = e;
        sum += e;
    }
    sum = block_sum(sum, scratch);  // syncs: every lg[c] is written
    const float inv = 1.0f / sum;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int c = 0; c < nc; ++c) {
            const unsigned long long p = ct ? (unsigned long long)ct[c] : c;
            acc += lg[c] * kv_at<VT>(vc, vrb, p, kvh * hd + i);
        }
        out[qoff + i] = acc * inv * sigmoidf_(gate[qoff + i]);
    }
}

// Attention split over the cells (flash-decoding): block (kvh, t, j) takes cells
// j·ATT_SPLIT .. (j + 1)·ATT_SPLIT of token t for the g = nh / nkv query heads of KV head kvh,
// and writes per head its unnormalized output, max logit and exp-sum to
// part[(t·nh + h)·nsplit + j] (hd + 2 f32); `qsa_attend_combine` merges them. The block stages
// tiles of ATT_TILE key (then value) rows in shared memory, all threads loading at once (a warp
// walking its cells one by one waits a global latency per cell); a warp per cell computes the
// logits of the g heads, a warp per head its softmax and values (a lane holds hd / 32 output
// dims). 256 threads (att_stage assumes it); hd ≤ 256, a multiple of 32; g ≤ 8.
#define ATT_SPLIT 64
#define ATT_TILE 16
#define ATT_MAX_HD 256
#define ATT_MAX_GROUP 8
// Stages rows rows[tb .. tb + tn) (columns col .. col + hd) of a KV cache into tile as f32. A
// thread keeps one column (256 / hd rows per pass); all its raw loads are issued unconditionally
// (rows past tn reread row tb) before any conversion, so they are in flight together.
template <int T>
__device__ __forceinline__ void att_stage(float (*tile)[ATT_MAX_HD], const kv_u8 *c,
                                          unsigned long long rb,
                                          const unsigned long long *rows, unsigned int tb,
                                          unsigned int tn, unsigned long long col,
                                          unsigned int hd) {
    const unsigned int rpp = 256 / hd;
    const unsigned int r0 = threadIdx.x / hd, i = threadIdx.x % hd;
    if (r0 >= rpp) return;
    const unsigned long long ci = col + i;
    unsigned int raw[ATT_TILE];
    unsigned short sc[ATT_TILE];
#pragma unroll
    for (unsigned int r = 0; r < ATT_TILE; ++r) {
        const unsigned int row = r0 + r * rpp;
        const kv_u8 *base = c + rows[tb + (row < tn ? row : 0)] * rb;
        if (T == KV_F32) {
            raw[r] = ((const unsigned int *)base)[ci];
        } else if (T == KV_F16) {
            raw[r] = ((const unsigned short *)base)[ci];
        } else {
            const kv_u8 *b = base + (ci / 32) * 34;
            sc[r] = *(const unsigned short *)b;
            raw[r] = (unsigned int)(int)(signed char)b[2 + ci % 32];
        }
    }
#pragma unroll
    for (unsigned int r = 0; r < ATT_TILE; ++r) {
        const unsigned int row = r0 + r * rpp;
        if (row < tn) {
            float v;
            if (T == KV_F32) v = __uint_as_float(raw[r]);
            else if (T == KV_F16) v = kv_h2f((unsigned short)raw[r]);
            else v = kv_h2f(sc[r]) * (float)(int)raw[r];
            tile[row][i] = v;
        }
    }
}

template <int KT, int VT>
__device__ void qsa_attend_part_impl(float *part, const float *q, const kv_u8 *kc,
                                     const kv_u8 *vc, const int *cells,
                                     const unsigned int *ncells, unsigned int cell_stride,
                                     unsigned int pos0, unsigned int nh, unsigned int nkv,
                                     unsigned int hd, unsigned long long krb,
                                     unsigned long long vrb, unsigned int nsplit) {
    __shared__ float qs[ATT_MAX_GROUP][ATT_MAX_HD], lg[ATT_MAX_GROUP][ATT_SPLIT];
    __shared__ float tile[ATT_TILE][ATT_MAX_HD];
    __shared__ unsigned long long rows[ATT_SPLIT];
    const unsigned int kvh = blockIdx.x, t = blockIdx.y, j = blockIdx.z;
    const unsigned int g = nh / nkv, h0 = kvh * g;
    const unsigned int nc = cells ? ncells[t] : pos0 + t + 1;
    const int *ct = cells ? cells + (unsigned long long)t * cell_stride : nullptr;
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    const unsigned int c0 = j * ATT_SPLIT;
    const unsigned int c1 = min(nc, c0 + ATT_SPLIT);
    if (c0 >= nc) {  // uniform over the block
        for (unsigned int hh = warp; hh < g; hh += nw) {
            float *pt = part + ((unsigned long long)(t * nh + h0 + hh) * nsplit + j) * (hd + 2);
            for (unsigned int i = lane; i < hd; i += 32) pt[i] = 0.0f;
            if (lane == 0) {
                pt[hd] = NEG_INF;
                pt[hd + 1] = 0.0f;
            }
        }
        return;
    }
    const unsigned int len = c1 - c0;
    const float *qt = q + (unsigned long long)t * nh * hd + (unsigned long long)h0 * hd;
    for (unsigned int i = threadIdx.x; i < g * hd; i += blockDim.x) qs[i / hd][i % hd] = qt[i];
    for (unsigned int c = threadIdx.x; c < len; c += blockDim.x)
        rows[c] = ct ? (unsigned long long)ct[c0 + c] : c0 + c;
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)hd);
    const unsigned int nd = hd / 32;
    const unsigned long long col = (unsigned long long)kvh * hd;
    // Logits, a tile of key rows at a time.
    for (unsigned int tb = 0; tb < len; tb += ATT_TILE) {
        const unsigned int tn = min(ATT_TILE, len - tb);
        att_stage<KT>(tile, kc, krb, rows, tb, tn, col, hd);
        __syncthreads();
        for (unsigned int ci = warp; ci < tn; ci += nw) {
            float d[ATT_MAX_GROUP];
#pragma unroll
            for (unsigned int hh = 0; hh < ATT_MAX_GROUP; ++hh) {
                d[hh] = 0.0f;
                if (hh < g) {
#pragma unroll
                    for (unsigned int k = 0; k < ATT_MAX_HD / 32; ++k)
                        if (k < nd) d[hh] += qs[hh][lane + 32 * k] * tile[ci][lane + 32 * k];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (unsigned int hh = 0; hh < ATT_MAX_GROUP; ++hh)
                    d[hh] += __shfl_xor_sync(0xffffffffu, d[hh], off);
            if (lane == 0)
#pragma unroll
                for (unsigned int hh = 0; hh < ATT_MAX_GROUP; ++hh)
                    if (hh < g) lg[hh][tb + ci] = d[hh] * scale;
        }
        __syncthreads();
    }
    // Softmax of the split, a warp per head (g ≤ nw: one head per warp at most).
    float mx = NEG_INF, sum = 0.0f;
    const bool head = warp < g;
    if (head) {
        for (unsigned int c = lane; c < len; c += 32) mx = fmaxf(mx, lg[warp][c]);
        mx = warp_max(mx);
        for (unsigned int c = lane; c < len; c += 32) {
            const float e = expf(lg[warp][c] - mx);
            lg[warp][c] = e;
            sum += e;
        }
        sum = warp_sum(sum);
    }
    // Values, a tile of rows at a time.
    float acc[ATT_MAX_HD / 32];
#pragma unroll
    for (unsigned int k = 0; k < ATT_MAX_HD / 32; ++k) acc[k] = 0.0f;
    for (unsigned int tb = 0; tb < len; tb += ATT_TILE) {
        const unsigned int tn = min(ATT_TILE, len - tb);
        __syncthreads();  // the previous tile is consumed; lg holds the exponentials
        att_stage<VT>(tile, vc, vrb, rows, tb, tn, col, hd);
        __syncthreads();
        if (head)
            for (unsigned int ci = 0; ci < tn; ++ci) {
                const float e = lg[warp][tb + ci];
#pragma unroll
                for (unsigned int k = 0; k < ATT_MAX_HD / 32; ++k)
                    if (k < nd) acc[k] += e * tile[ci][lane + 32 * k];
            }
    }
    if (head) {
        float *pt = part + ((unsigned long long)(t * nh + h0 + warp) * nsplit + j) * (hd + 2);
#pragma unroll
        for (unsigned int k = 0; k < ATT_MAX_HD / 32; ++k)
            if (k < nd) pt[lane + 32 * k] = acc[k];
        if (lane == 0) {
            pt[hd] = mx;
            pt[hd + 1] = sum;
        }
    }
}

// out[t, h] = Σ_j acc_j·e^(m_j − M) / Σ_j s_j·e^(m_j − M) · σ(gate) over the splits of
// `qsa_attend_part_*` (block (h, t)); the split weights e^(m_j − M) computed once in shared
// memory (at most ATT_MAX_SPLITS splits, else recomputed per output).
#define ATT_MAX_SPLITS 1024
extern "C" __global__ void qsa_attend_combine(float *out, const float *part, const float *gate,
                                              unsigned int nh, unsigned int hd,
                                              unsigned int nsplit) {
    __shared__ float wj[ATT_MAX_SPLITS];
    __shared__ float scratch[32];
    const unsigned int h = blockIdx.x, t = blockIdx.y;
    const float *pt = part + (unsigned long long)(t * nh + h) * nsplit * (hd + 2);
    float m = NEG_INF;
    for (unsigned int j = threadIdx.x; j < nsplit; j += blockDim.x)
        m = fmaxf(m, pt[j * (hd + 2) + hd]);
    m = block_max(m, scratch);
    float den = 0.0f;
    for (unsigned int j = threadIdx.x; j < nsplit; j += blockDim.x) {
        const float *pj = pt + j * (hd + 2);
        const float w = pj[hd + 1] > 0.0f ? expf(pj[hd] - m) : 0.0f;
        if (j < ATT_MAX_SPLITS) wj[j] = w;
        den += pj[hd + 1] * w;
    }
    den = block_sum(den, scratch);  // syncs: every wj is written
    const unsigned long long qoff = (unsigned long long)t * nh * hd + h * hd;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.0f;
        for (unsigned int j = 0; j < nsplit; ++j) {
            const float *pj = pt + j * (hd + 2);
            const float w = j < ATT_MAX_SPLITS
                                ? wj[j]
                                : (pj[hd + 1] > 0.0f ? expf(pj[hd] - m) : 0.0f);
            a += pj[i] * w;
        }
        out[qoff + i] = a / den * sigmoidf_(gate[qoff + i]);
    }
}

#define QSA_ATTEND(NAME, KT, VT)                                                                \
    extern "C" __global__ void qsa_attend_##NAME(                                                 \
        float *out, const float *q, const float *gate, const kv_u8 *kc, const kv_u8 *vc,          \
        const int *cells, const unsigned int *ncells, unsigned int cell_stride,                   \
        unsigned int pos0, unsigned int nh, unsigned int nkv, unsigned int hd,                    \
        unsigned long long krb, unsigned long long vrb) {                                         \
        qsa_attend_impl<KT, VT>(out, q, gate, kc, vc, cells, ncells, cell_stride, pos0, nh, nkv,  \
                                hd, krb, vrb);                                                    \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(256) qsa_attend_part_##NAME(                     \
        float *part, const float *q, const kv_u8 *kc, const kv_u8 *vc, const int *cells,          \
        const unsigned int *ncells, unsigned int cell_stride, unsigned int pos0,                  \
        unsigned int nh, unsigned int nkv, unsigned int hd, unsigned long long krb,               \
        unsigned long long vrb, unsigned int nsplit) {                                            \
        qsa_attend_part_impl<KT, VT>(part, q, kc, vc, cells, ncells, cell_stride, pos0, nh, nkv,  \
                                     hd, krb, vrb, nsplit);                                       \
    }
QSA_ATTEND(f32_f32, KV_F32, KV_F32)
QSA_ATTEND(f32_f16, KV_F32, KV_F16)
QSA_ATTEND(f32_q8_0, KV_F32, KV_Q8_0)
QSA_ATTEND(f16_f32, KV_F16, KV_F32)
QSA_ATTEND(f16_f16, KV_F16, KV_F16)
QSA_ATTEND(f16_q8_0, KV_F16, KV_Q8_0)
QSA_ATTEND(q8_0_f32, KV_Q8_0, KV_F32)
QSA_ATTEND(q8_0_f16, KV_Q8_0, KV_F16)
QSA_ATTEND(q8_0_q8_0, KV_Q8_0, KV_Q8_0)

// ---- MoE (reference/moe.rs) --------------------------------------------------------------------

// dst[i] = src[ids[i]] for rows of `width` f32.
extern "C" __global__ void gather_rows_f32(float *dst, const float *src, const unsigned int *ids,
                                           unsigned int width, unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long r = i / width;
        dst[i] = src[(unsigned long long)ids[r] * width + i % width];
    }
}

// y[t] = Σ_r w[t][r]·eo[slot[t][r]] (ranks in order, as moe::forward adds them), plus
// σ(sg[t])·so[t] when the shared expert output `so` is given.
extern "C" __global__ void moe_combine(float *y, const float *eo, const unsigned int *slot,
                                       const float *wts, unsigned int n_used, unsigned int width,
                                       const float *so, const float *sg,
                                       unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long t = i / width, c = i % width;
        float acc = 0.0f;
        for (unsigned int r = 0; r < n_used; ++r) {
            const unsigned long long k = t * n_used + r;
            const float v = eo[(unsigned long long)slot[k] * width + c] * wts[k];
            acc = r == 0 ? v : acc + v;
        }
        if (so) acc += so[i] * sigmoidf_(sg[t]);
        y[i] = acc;
    }
}

// ---- Engram (reference/engram.rs) --------------------------------------------------------------

// Per-stream gate (engram::gates): x = (norm(key_s)·norm(res_s)) / √n_embd,
// gate = σ(sgn(x)·√max(|x|, 1e-6)). Block per (stream, token).
extern "C" __global__ void engram_gate(float *gates, const float *key, const float *res,
                                       const float *nk, const float *nq, unsigned int n_embd,
                                       unsigned int count, float eps) {
    const unsigned long long ts = (unsigned long long)blockIdx.y * count + blockIdx.x;
    const float *k = key + ts * n_embd, *r = res + ts * n_embd;
    const float *wk = nk + (unsigned long long)blockIdx.x * n_embd;
    const float *wq = nq + (unsigned long long)blockIdx.x * n_embd;
    float sk = 0.0f, sr = 0.0f;
    for (unsigned int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        sk += k[i] * k[i];
        sr += r[i] * r[i];
    }
    sk = bsum(sk);
    sr = bsum(sr);
    const float ck = 1.0f / sqrtf(sk / n_embd + eps), cr = 1.0f / sqrtf(sr / n_embd + eps);
    float d = 0.0f;
    for (unsigned int i = threadIdx.x; i < n_embd; i += blockDim.x)
        d += (k[i] * ck * wk[i]) * (r[i] * cr * wq[i]);
    d = bsum(d);
    if (threadIdx.x == 0) {
        const float x = d * (1.0f / sqrtf((float)n_embd));
        const float mag = sqrtf(fmaxf(fabsf(x), 1e-6f));
        const float sg = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        gates[ts] = sigmoidf_(sg * mag);
    }
}

// gated[t][s][c] = value[t][c]·gates[t][s]
extern "C" __global__ void engram_gated(float *gated, const float *value, const float *gates,
                                        unsigned int n_embd, unsigned int count,
                                        unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long ts = i / n_embd, t = ts / count;
        gated[i] = value[t * n_embd + i % n_embd] * gates[ts];
    }
}

#define ENGRAM_MAX_HIST 64

// Dilated causal conv + SiLU (engram::conv_step) over n consecutive tokens, then
// res += gated + conv. One thread per channel; `hist` holds `hlen` inputs per channel, oldest
// first, and is advanced. Tap j reads the input (kernel − 1 − j)·dil steps back.
extern "C" __global__ void engram_conv(float *res, float *hist, const float *normed,
                                       const float *gated, const float *w, unsigned int width,
                                       unsigned int kernel, unsigned int dil, unsigned int hlen,
                                       unsigned int n) {
    RUSTICO_FOR_EACH(c, width) {
        float hc[ENGRAM_MAX_HIST];
        for (unsigned int i = 0; i < hlen; ++i) hc[i] = hist[c * hlen + i];
        for (unsigned int t = 0; t < n; ++t) {
            const unsigned long long i = (unsigned long long)t * width + c;
            const float x = normed[i];
            double acc = 0.0;
            for (unsigned int j = 0; j < kernel; ++j) {
                const unsigned int back = (kernel - 1 - j) * dil;
                const float v = back == 0 ? x : hc[hlen - back];
                acc += (double)(w[c * kernel + j] * v);
            }
            res[i] += gated[i] + siluf_((float)acc);
            if (hlen > 0) {
                for (unsigned int k = 0; k + 1 < hlen; ++k) hc[k] = hc[k + 1];
                hc[hlen - 1] = x;
            }
        }
        for (unsigned int i = 0; i < hlen; ++i) hist[c * hlen + i] = hc[i];
    }
}

// ---- K/V block cache (decode with the K/V rows in RAM) -----------------------------------------
// Per attention layer: nslots VRAM slots of kp rows (K and V). slot_of[b] = slot + 1 of block b
// (0: not cached), block_of[s] = block + 1 (0: free), filled[s] = rows of its block copied,
// last_use[s] = step of the last use, seen[b] = step in which block b was last listed.
// ctrl: [0] step, [1] ring hand; stats (shared by the layers): [0] blocks served from the cache,
// [1] blocks copied (u64).

// One block of 1024 threads. Lists the blocks the n tokens' cells (qsa_select's lists) touch;
// keeps the cached ones (copying them again when rows were added since: rows < pos_end exist);
// gives the others the slots not used in this step, in ring order from the hand (evicting
// their blocks); and writes the cells remapped to cache rows (slot·kp + p % kp). copies[2c],
// [2c+1] = block, slot to copy from RAM; ncopy[0] their count. need holds 2 · max_need u32.
// The host keeps nslots ≥ max(max_need, blockDim.x) and max_need ≥ the blocks listed.
extern "C" __global__ void kvc_plan(int *remap, unsigned int *copies, unsigned int *ncopy,
                                    unsigned int *slot_of, unsigned int *block_of,
                                    unsigned int *filled, unsigned int *last_use,
                                    unsigned int *seen, unsigned int *ctrl,
                                    unsigned long long *stats, unsigned int *need,
                                    const int *cells, const unsigned int *counts,
                                    unsigned int n, unsigned int stride, unsigned int kp,
                                    unsigned int pos_end, unsigned int nslots,
                                    unsigned int max_need) {
    __shared__ unsigned int s_step, s_nneed, s_nmiss, s_ncopy, s_hand, s_assigned, s_last;
    __shared__ unsigned int ws[32];
    unsigned int *miss = need + max_need;
    const unsigned int tid = threadIdx.x, bd = blockDim.x;
    if (tid == 0) {
        s_step = ctrl[0] + 1;
        ctrl[0] = s_step;
        s_nneed = s_nmiss = s_ncopy = s_assigned = 0;
        s_hand = ctrl[1];
    }
    __syncthreads();
    const unsigned int step = s_step;
    for (unsigned int i = tid; i < n * stride; i += bd) {
        const unsigned int t = i / stride, j = i % stride;
        if (j >= counts[t]) continue;
        const unsigned int b = (unsigned int)cells[i] / kp;
        if (atomicExch(&seen[b], step) != step) need[atomicAdd(&s_nneed, 1)] = b;
    }
    __syncthreads();
    const unsigned int nneed = s_nneed;
    for (unsigned int k = tid; k < nneed; k += bd) {
        const unsigned int b = need[k], s1 = slot_of[b];
        if (s1) {
            const unsigned int rows = min(kp, pos_end - b * kp);
            last_use[s1 - 1] = step;
            if (filled[s1 - 1] < rows) {
                filled[s1 - 1] = rows;
                const unsigned int c = atomicAdd(&s_ncopy, 1);
                copies[2 * c] = b;
                copies[2 * c + 1] = s1 - 1;
            }
        } else {
            miss[atomicAdd(&s_nmiss, 1)] = b;
        }
    }
    __syncthreads();
    const unsigned int nmiss = s_nmiss;
    while (s_assigned < nmiss) {
        const unsigned int assigned = s_assigned, hand = s_hand;
        const unsigned int s = (hand + tid) % nslots;
        const unsigned int elig = last_use[s] != step ? 1u : 0u;
        unsigned int total;
        const unsigned int rank = block_scan(elig, ws, &total);
        if (tid == 0) s_last = 0;
        __syncthreads();
        if (elig && assigned + rank < nmiss) {
            const unsigned int b = miss[assigned + rank], old = block_of[s];
            if (old) slot_of[old - 1] = 0;
            slot_of[b] = s + 1;
            block_of[s] = b + 1;
            filled[s] = min(kp, pos_end - b * kp);
            last_use[s] = step;
            const unsigned int c = atomicAdd(&s_ncopy, 1);
            copies[2 * c] = b;
            copies[2 * c + 1] = s;
            atomicMax(&s_last, tid + 1);
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int take = min(total, nmiss - assigned);
            s_assigned = assigned + take;
            s_hand = (hand + (s_assigned == nmiss ? s_last : bd)) % nslots;
        }
        __syncthreads();
    }
    for (unsigned int i = tid; i < n * stride; i += bd) {
        const unsigned int t = i / stride, j = i % stride;
        if (j >= counts[t]) continue;
        const unsigned int p = (unsigned int)cells[i];
        remap[i] = (int)((slot_of[p / kp] - 1) * kp + p % kp);
    }
    if (tid == 0) {
        ctrl[1] = s_hand;
        ncopy[0] = s_ncopy;
        stats[0] += nneed - s_ncopy;
        stats[1] += s_ncopy;
    }
}

// Block c < ncopy[0] copies the kp K and V rows of block copies[2c] from RAM (mapped: read over
// PCIe) to slot copies[2c + 1] of the cache; 16-byte words when the block sizes allow, else
// 2-byte (row sizes are even).
extern "C" __global__ void kvc_copy(kv_u8 *ck, kv_u8 *cv, const kv_u8 *hk, const kv_u8 *hv,
                                    const unsigned int *copies, const unsigned int *ncopy,
                                    unsigned int kp, unsigned long long krb,
                                    unsigned long long vrb) {
    const unsigned int c = blockIdx.x;
    if (c >= ncopy[0]) return;
    const unsigned long long b = copies[2 * c], s = copies[2 * c + 1];
    const unsigned long long kb = kp * krb, vb = kp * vrb;
    const kv_u8 *src[2] = {hk + b * kb, hv + b * vb};
    kv_u8 *dst[2] = {ck + s * kb, cv + s * vb};
    const unsigned long long len[2] = {kb, vb};
    for (int m = 0; m < 2; ++m) {
        if (len[m] % 16 == 0) {
            const uint4 *a = (const uint4 *)src[m];
            uint4 *d = (uint4 *)dst[m];
            for (unsigned long long i = threadIdx.x; i < len[m] / 16; i += blockDim.x) d[i] = a[i];
        } else {
            const unsigned short *a = (const unsigned short *)src[m];
            unsigned short *d = (unsigned short *)dst[m];
            for (unsigned long long i = threadIdx.x; i < len[m] / 2; i += blockDim.x) d[i] = a[i];
        }
    }
}

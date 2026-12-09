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

// GQA softmax attention of token t, head h (block (h, t)) over its cells, times σ(gate)
// (qsa::attend). Dense (`cells` null): positions 0 ..= pos0 + t; otherwise the `ncells[t]`
// positions at `cells + t·cell_stride`. Dynamic shared memory: hd + max cells floats.
extern "C" __global__ void qsa_attend(float *out, const float *q, const float *gate,
                                      const float *kc, const float *vc, const int *cells,
                                      const unsigned int *ncells, unsigned int cell_stride,
                                      unsigned int pos0, unsigned int nh, unsigned int nkv,
                                      unsigned int hd) {
    extern __shared__ float sm[];
    float *qs = sm, *lg = sm + hd;
    const unsigned int h = blockIdx.x, t = blockIdx.y;
    const unsigned int kvh = h / (nh / nkv), kvd = nkv * hd;
    const unsigned int nc = cells ? ncells[t] : pos0 + t + 1;
    const int *ct = cells ? cells + (unsigned long long)t * cell_stride : nullptr;
    const unsigned long long qoff = (unsigned long long)t * nh * hd + h * hd;
    for (unsigned int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[qoff + i];
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)hd);
    const unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    for (unsigned int c = warp; c < nc; c += nw) {
        const unsigned long long p = ct ? (unsigned long long)ct[c] : c;
        const float *k = kc + p * kvd + kvh * hd;
        float d = 0.0f;
        for (unsigned int i = lane; i < hd; i += 32) d += qs[i] * k[i];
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
            acc += lg[c] * vc[p * kvd + kvh * hd + i];
        }
        out[qoff + i] = acc * inv * sigmoidf_(gate[qoff + i]);
    }
}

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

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

// out[t][s] = [e[t] | h[t][s]] (rows of 2 * n_embd): the MTP block's eh_proj input
extern "C" __global__ void hc_concat(float *out, const float *e, const float *h,
                                     unsigned int n_embd, unsigned int count,
                                     unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long row = i / (2ULL * n_embd);
        const unsigned int c = i % (2ULL * n_embd);
        const unsigned long long t = row / count;
        out[i] = c < n_embd ? e[t * n_embd + c] : h[row * n_embd + (c - n_embd)];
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

// Fused hc_combine + rms_norm_f32 (K4.3): updates `res` in place and writes RMS-normalized `xn`
// in a single pass over `res` using float4 loads/stores when aligned (1 block per (stream, token)).
extern "C" __global__ void hc_combine_rms_norm(float *xn, float *res, const float *out,
                                               const float *inject, const float *norm_w,
                                               unsigned int n_embd, unsigned int count,
                                               float eps) {
    __shared__ float scratch[32];
    const unsigned int stream = blockIdx.x;
    const unsigned int tok = blockIdx.y;
    const unsigned long long ts = (unsigned long long)tok * count + stream;
    const float g = 2.0f * sigmoidf_(inject[ts]);
    float *rr = res + ts * n_embd;
    float *yr = xn + ts * n_embd;
    const float *orow = out + (unsigned long long)tok * n_embd;
    const float *wr = norm_w + (unsigned long long)stream * n_embd;
    float s = 0.0f;
    if ((n_embd & 3) == 0) {
        const unsigned int n4 = n_embd >> 2;
        float4 *rr4 = (float4 *)rr;
        const float4 *o4 = (const float4 *)orow;
        for (unsigned int c = threadIdx.x; c < n4; c += blockDim.x) {
            float4 rv = rr4[c];
            const float4 ov = o4[c];
            rv.x += ov.x * g;
            rv.y += ov.y * g;
            rv.z += ov.z * g;
            rv.w += ov.w * g;
            rr4[c] = rv;
            s += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        }
        s = block_sum(s, scratch);
        const float scale = 1.0f / sqrtf(s / n_embd + eps);
        float4 *yr4 = (float4 *)yr;
        const float4 *w4 = (const float4 *)wr;
        for (unsigned int c = threadIdx.x; c < n4; c += blockDim.x) {
            const float4 rv = rr4[c];
            const float4 wv = w4[c];
            yr4[c] = make_float4(rv.x * scale * wv.x, rv.y * scale * wv.y, rv.z * scale * wv.z,
                                 rv.w * scale * wv.w);
        }
    } else {
        for (unsigned int c = threadIdx.x; c < n_embd; c += blockDim.x) {
            const float v = rr[c] + orow[c] * g;
            rr[c] = v;
            s += v * v;
        }
        s = block_sum(s, scratch);
        const float scale = 1.0f / sqrtf(s / n_embd + eps);
        for (unsigned int c = threadIdx.x; c < n_embd; c += blockDim.x) {
            yr[c] = rr[c] * scale * wr[c];
        }
    }
}

// ---- Gated DeltaNet (reference/deltanet.rs) ----------------------------------------------------

#define DN_MAX_KERNEL 8

// Causal depthwise conv + SiLU over n consecutive tokens (deltanet::conv_step): one thread per
// channel; `qkv` rows have `stride` values (the q|k|v channels first), `state` holds the last
// kernel − 1 inputs per channel, oldest first, and is advanced.
extern "C" __global__ void dn_conv(float *out, float *state, float *conv_snap, const float *qkv,
                                   const float *w, unsigned int ch, unsigned int stride,
                                   unsigned int kernel, unsigned int n) {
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
            if (conv_snap && k1 > 0) {
                float *dst = conv_snap + ((unsigned long long)t * ch + c) * k1;
                for (unsigned int i = 0; i < k1; ++i) dst[i] = st[i];
            }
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

// Lazy-snapshot variant of `dn_delta`: replays `n_prev` committed tokens from (`prev_conv`,
// `prev_g`, `prev_beta`) into `m[e]`, writes `m[e]` back to `ssm` when committing without writing
// the current pass (`n_prev > 0 && write_ssm == 0`), runs `n` new tokens producing `out`, and
// writes final `ssm` only when `write_ssm != 0`. Supports `n == 0` (flush-only, `out` may be
// null).
extern "C" __global__ void dn_delta_replay(float *out, float *ssm, const float *conv,
                                           const float *g, const float *beta,
                                           const float *prev_conv, const float *prev_g,
                                           const float *prev_beta, unsigned int nk,
                                           unsigned int nv, unsigned int hd, unsigned int ch,
                                           unsigned int n_prev, unsigned int n,
                                           unsigned int write_ssm) {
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
    for (unsigned int t = 0; t < n_prev; ++t) {
        const float *ct = prev_conv + (unsigned long long)t * ch;
        const float *k = ct + qk + kh * hd;
        const float v = ct[2 * qk + h * hd + j];
        const float decay = expf(prev_g[(unsigned long long)t * nv + h]);
        const float b = prev_beta[(unsigned long long)t * nv + h];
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
#pragma unroll
        for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
            if (e < per) m[e] += kv[e] * delta;
    }
    if (n_prev > 0 && write_ssm == 0) {
#pragma unroll
        for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
            if (e < per) row[lane + 32 * e] = m[e];
    }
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
    if (write_ssm != 0) {
#pragma unroll
        for (unsigned int e = 0; e < DN_MAX_PER_LANE; ++e)
            if (e < per) row[lane + 32 * e] = m[e];
    }
}

// The delta rule in chunks of C tokens (WY form of the gated delta rule, as in the chunked
// kernels of flash-linear-attention / ggml's `gated_delta_net` chunked path; derivation in
// docs/adr/ADR-003-deltanet-chunked.md), for head_dim 128. With S the k × v state at the chunk
// start, G_t the cumulative log decay inside the chunk and γ_t = e^{G_t}:
//   (I + A) U = diag(β) (V − diag(γ) K S),   A[t][s] = β_t e^{G_t − G_s} k_t·k_s  (s < t)
//   o_t = γ_t S^T q_t + Σ_{s ≤ t} e^{G_t − G_s} (q_t·k_s) u_s
//   S' = γ_C S + Σ_t e^{G_C − G_t} k_t u_t^T
// Block (head, column group): 2 threads per state column j, each holding 64 values of it in
// registers. K and Q of the chunk are staged in shared memory (rows of 132: no bank
// conflicts with float4 loads), U per column group. The triangular solve and the output run per
// column.
#define DNC_HD 128
#define DNC_KS (DNC_HD + 4)  // row stride of K and Q: float4-aligned, 8 rows cover the 32 banks

template <int C, int COLS>
__device__ void dn_delta_chunked_impl(float *out, float *ssm, const float *conv, const float *g,
                                      const float *beta, unsigned int nk, unsigned int nv,
                                      unsigned int ch, unsigned int n) {
    extern __shared__ __align__(16) float dsm[];
    float *Ks = dsm;                // C × DNC_KS
    float *Qs = Ks + C * DNC_KS;    // C × DNC_KS
    float *Us = Qs + C * DNC_KS;    // C × COLS
    float *As = Us + C * COLS;      // C × C
    float *Ms = As + C * C;         // C × C
    float *Gs = Ms + C * C;         // C: cumulative log decay
    float *Bs = Gs + C;             // C: β
    float *Ga = Bs + C;             // C: γ_t = e^{G_t}
    float *Gc = Ga + C;             // C: e^{G_C − G_t}
    constexpr int NT = 2 * COLS;
    const unsigned int h = blockIdx.x, tid = threadIdx.x;
    const unsigned int jl = tid >> 1, half = tid & 1, j = blockIdx.y * COLS + jl;
    const unsigned int kh = h % nk, qk = nk * DNC_HD;
    // Thread `half` holds S[8m + 4·half + r][j] in S[4m + r] (m < 16, r < 4): its K and Q
    // values are float4 loads, the other half's at the next 16 bytes (other banks).
    float *row = ssm + (unsigned long long)h * DNC_HD * DNC_HD + (unsigned long long)j * DNC_HD;
    float S[DNC_HD / 2];
#pragma unroll
    for (int m = 0; m < DNC_HD / 8; ++m)
#pragma unroll
        for (int r = 0; r < 4; ++r) S[4 * m + r] = row[8 * m + 4 * half + r];
    const float scale = rsqrtf((float)DNC_HD);
    for (unsigned int c0 = 0; c0 < n; c0 += C) {
        const int cn = min((unsigned int)C, n - c0);
        for (int idx = tid; idx < C * DNC_HD / 4; idx += NT) {
            const int t = idx / (DNC_HD / 4), i = 4 * (idx % (DNC_HD / 4));
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
            if (t < cn) {
                const float *ct = conv + (unsigned long long)(c0 + t) * ch;
                qv = make_float4(ct[kh * DNC_HD + i], ct[kh * DNC_HD + i + 1],
                                 ct[kh * DNC_HD + i + 2], ct[kh * DNC_HD + i + 3]);
                kv = make_float4(ct[qk + kh * DNC_HD + i], ct[qk + kh * DNC_HD + i + 1],
                                 ct[qk + kh * DNC_HD + i + 2], ct[qk + kh * DNC_HD + i + 3]);
            }
            *(float4 *)(Ks + t * DNC_KS + i) = kv;
            *(float4 *)(Qs + t * DNC_KS + i) = qv;
        }
        for (int idx = tid; idx < C * COLS; idx += NT) {
            const int t = idx / COLS, c = idx % COLS;
            Us[idx] = t < cn ? conv[(unsigned long long)(c0 + t) * ch + 2 * qk + h * DNC_HD +
                                    blockIdx.y * COLS + c]
                             : 0.0f;
        }
        if (tid < 32) {
            float gv = (int)tid < cn ? g[(unsigned long long)(c0 + tid) * nv + h] : 0.0f;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = __shfl_up_sync(0xffffffff, gv, o);
                if ((int)tid >= o) gv += u;
            }
            const float glast = __shfl_sync(0xffffffff, gv, cn - 1);
            if (tid < C) {
                Gs[tid] = gv;
                Ga[tid] = expf(gv);
                Gc[tid] = expf(glast - gv);
                Bs[tid] = (int)tid < cn ? beta[(unsigned long long)(c0 + tid) * nv + h] : 0.0f;
            }
        }
        __syncthreads();
        // A and M (rows past the chunk are zero).
        for (int e = tid; e < C * C; e += NT) {
            const int t = e / C, s = e % C;
            float a = 0.0f, m = 0.0f;
            if (t < cn && s <= t) {
                float kk = 0.0f, qq = 0.0f;
                const float4 *kt = (const float4 *)(Ks + t * DNC_KS);
                const float4 *ks = (const float4 *)(Ks + s * DNC_KS);
                const float4 *qt = (const float4 *)(Qs + t * DNC_KS);
#pragma unroll 8
                for (int i = 0; i < DNC_HD / 4; ++i) {
                    const float4 x = kt[i], y = ks[i], z = qt[i];
                    kk = fmaf(x.x, y.x, fmaf(x.y, y.y, fmaf(x.z, y.z, fmaf(x.w, y.w, kk))));
                    qq = fmaf(z.x, y.x, fmaf(z.y, y.y, fmaf(z.z, y.z, fmaf(z.w, y.w, qq))));
                }
                const float d = expf(Gs[t] - Gs[s]);
                a = s < t ? Bs[t] * d * kk : 0.0f;
                m = d * qq;
            }
            As[e] = a;
            Ms[e] = m;
        }
        // K S and Q S for this column: R = β (V − γ K S) into Us, γ Q S to `out`.
        for (int t = 0; t < cn; ++t) {
            const float4 *kt = (const float4 *)(Ks + t * DNC_KS + 4 * half);
            const float4 *qt = (const float4 *)(Qs + t * DNC_KS + 4 * half);
            float pk = 0.0f, pq = 0.0f;
#pragma unroll
            for (int m = 0; m < DNC_HD / 8; ++m) {
                const float4 x = kt[2 * m], z = qt[2 * m];
                pk = fmaf(x.x, S[4 * m], fmaf(x.y, S[4 * m + 1], fmaf(x.z, S[4 * m + 2], fmaf(x.w, S[4 * m + 3], pk))));
                pq = fmaf(z.x, S[4 * m], fmaf(z.y, S[4 * m + 1], fmaf(z.z, S[4 * m + 2], fmaf(z.w, S[4 * m + 3], pq))));
            }
            pk += __shfl_xor_sync(0xffffffff, pk, 1);
            pq += __shfl_xor_sync(0xffffffff, pq, 1);
            if (half == 0) {
                const float gam = Ga[t];
                float *u = Us + t * COLS + jl;
                *u = Bs[t] * (*u - gam * pk);
                out[(unsigned long long)(c0 + t) * nv * DNC_HD + h * DNC_HD + j] = gam * pq;
            }
        }
        __syncthreads();
        // (I + A) U = R by forward substitution, and the outputs, per column.
        if (half == 0) {
            for (int t = 0; t < cn; ++t) {
                float u = Us[t * COLS + jl];
                const float *at = As + t * C;
                for (int s = 0; s < t; ++s) u = fmaf(-at[s], Us[s * COLS + jl], u);
                Us[t * COLS + jl] = u;
                const float *mt = Ms + t * C;
                float o = 0.0f;
                for (int s = 0; s <= t; ++s) o = fmaf(mt[s], Us[s * COLS + jl], o);
                float *op = out + (unsigned long long)(c0 + t) * nv * DNC_HD + h * DNC_HD + j;
                *op = (*op + o) * scale;
            }
        }
        __syncthreads();
        // S' = γ_C S + Σ_t e^{G_C − G_t} k_t u_t^T.
        const float gamc = Ga[cn - 1];
#pragma unroll
        for (int i = 0; i < DNC_HD / 2; ++i) S[i] *= gamc;
        for (int t = 0; t < cn; ++t) {
            const float u = Us[t * COLS + jl] * Gc[t];
            const float4 *kt = (const float4 *)(Ks + t * DNC_KS + 4 * half);
#pragma unroll
            for (int m = 0; m < DNC_HD / 8; ++m) {
                const float4 x = kt[2 * m];
                S[4 * m] = fmaf(x.x, u, S[4 * m]);
                S[4 * m + 1] = fmaf(x.y, u, S[4 * m + 1]);
                S[4 * m + 2] = fmaf(x.z, u, S[4 * m + 2]);
                S[4 * m + 3] = fmaf(x.w, u, S[4 * m + 3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < DNC_HD / 8; ++m)
#pragma unroll
        for (int r = 0; r < 4; ++r) row[8 * m + 4 * half + r] = S[4 * m + r];
}

#define DN_CHUNKED(C, COLS)                                                                     \
    extern "C" __global__ void __launch_bounds__(2 * COLS) dn_delta_chunked_##C##_##COLS(        \
        float *out, float *ssm, const float *conv, const float *g, const float *beta,             \
        unsigned int nk, unsigned int nv, unsigned int ch, unsigned int n) {                      \
        dn_delta_chunked_impl<C, COLS>(out, ssm, conv, g, beta, nk, nv, ch, n);                   \
    }
// 16 tokens × 64 columns (2 blocks per head, ~22 KiB): measured fastest on sm_86 among
// 16/32 tokens × 32/64/128 columns (docs/bench/2026-12-10-deltanet-chunked.md).
DN_CHUNKED(16, 64)
DN_CHUNKED(32, 64)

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
#define KV_Q4_0 3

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
    if (T == KV_Q4_0) {
        const kv_u8 *b = r + (i / 32) * 18;  // block_q4_0: f16 d, 16 bytes (j, j + 16 nibbles)
        const unsigned int j = i % 32;
        const int nib = (b[2 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15;
        return kv_h2f(*(const unsigned short *)b) * (float)(nib - 8);
    }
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

// x → q4_0 blocks as ggml `quantize_row_q4_0_ref`: the value of largest magnitude (the first
// on ties) m, d = m / −8, q = min(15, (int8)(x / d + 8.5)); value j in the low nibble of byte j,
// j + 16 in the high one. Thread per value, warp per block, as kv_store_q8_0.
extern "C" __global__ void kv_store_q4_0(kv_u8 *dst, const float *x, unsigned long long total) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const float v = x[i];
        const float amax = warp_max(fabsf(v));
        const unsigned int first = __ffs(__ballot_sync(0xffffffffu, fabsf(v) == amax)) - 1;
        const float m = __shfl_sync(0xffffffffu, v, first);
        const float d = m / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int q = min(15, (int)(signed char)(int)(v * id + 8.5f));
        const int hi = __shfl_down_sync(0xffffffffu, q, 16);
        kv_u8 *b = dst + (i / 32) * 18;
        const unsigned int j = i % 32;
        if (j < 16) b[2 + j] = (kv_u8)(q | (hi << 4));
        if (j == 0) *(unsigned short *)b = kv_f2h(d);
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
        } else if (T == KV_Q4_0) {
            const kv_u8 *b = base + (ci / 32) * 18;
            const unsigned int j = ci % 32;
            sc[r] = *(const unsigned short *)b;
            raw[r] = (unsigned int)(((b[2 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15) - 8);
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

// ---- prefill attention: FlashAttention-2 over the union of a token tile's cells ------------
//
// Block (kvh, tile u): the qt = 32 / g tokens u·qt .. of the batch times the g query heads of KV
// head kvh are 32 query rows; the block walks the union of the blocks (kpool cells each) those
// tokens attend to, 64 cells at a time, with an online softmax (FlashAttention-2), masking per
// row the cells its token does not attend to. Q·Kᵀ and P·V on f16 tensor cores
// (mma.m16n8k16, f32 accumulation); q is scaled by 1/√hd before the f16 conversion. A K/V row
// is read once per tile instead of once per token. hd = 256.

// Union of the blocks the tokens of tile u select (qsa_select's cell lists), in order, with the
// mask of the tile's tokens that select each (bit tt); block per tile. Shared memory: qt bit
// planes of `nwords` words.
extern "C" __global__ void qsa_tile_blocks(unsigned int *ub, unsigned int *um, unsigned int *ucount,
                                           const int *cells, const unsigned int *counts,
                                           unsigned int stride, unsigned int n, unsigned int qt,
                                           unsigned int kp, unsigned int nwords,
                                           unsigned int ustride) {
    extern __shared__ unsigned int planes[];
    __shared__ unsigned int ws[32];
    const unsigned int u = blockIdx.x;
    for (unsigned int i = threadIdx.x; i < qt * nwords; i += blockDim.x) planes[i] = 0;
    __syncthreads();
    for (unsigned int tt = 0; tt < qt; ++tt) {
        const unsigned int t = u * qt + tt;
        if (t >= n) break;
        const unsigned int cnt = counts[t];
        for (unsigned int j = threadIdx.x; j < cnt; j += blockDim.x) {
            const unsigned int b = (unsigned int)cells[(unsigned long long)t * stride + j] / kp;
            atomicOr(&planes[tt * nwords + b / 32], 1u << (b % 32));
        }
    }
    __syncthreads();
    unsigned int base = 0;
    for (unsigned int w0 = 0; w0 < nwords; w0 += blockDim.x) {
        const unsigned int w = w0 + threadIdx.x;
        unsigned int uw = 0;
        if (w < nwords)
            for (unsigned int tt = 0; tt < qt; ++tt) uw |= planes[tt * nwords + w];
        unsigned int tot;
        unsigned int k = base + block_scan(__popc(uw), ws, &tot);
        while (uw) {
            const unsigned int bit = __ffs(uw) - 1;
            uw &= uw - 1;
            unsigned int mask = 0;
            for (unsigned int tt = 0; tt < qt; ++tt)
                mask |= ((planes[tt * nwords + w] >> bit) & 1u) << tt;
            if (k < ustride) {
                ub[(unsigned long long)u * ustride + k] = w * 32 + bit;
                um[(unsigned long long)u * ustride + k] = mask;
            }
            ++k;
        }
        base += tot;
    }
    if (threadIdx.x == 0) ucount[u] = min(base, ustride);
}

#define FA_ROWS 32
#define FA_CELLS 64
#define FA_HD 256
#define FA_QS (FA_HD + 8)     // halves per Q / K row: 132 words, conflict-free fragment loads
#define FA_VS (FA_CELLS + 8)  // halves per Vᵀ row / P row: 36 words
#define FA_KV_HALVES (FA_HD * FA_VS > FA_CELLS * FA_QS ? FA_HD * FA_VS : FA_CELLS * FA_QS)

__device__ __forceinline__ unsigned int fa_pack(float lo, float hi) {
    return (unsigned int)kv_f2h(lo) | ((unsigned int)kv_f2h(hi) << 16);
}

__device__ __forceinline__ void mma_f16(float *c, unsigned int a0, unsigned int a1,
                                        unsigned int a2, unsigned int a3, unsigned int b0,
                                        unsigned int b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// out[t, h] (n × nh·hd rows) = softmax attention × σ(gate). Dense when `ub` is null (the cells
// 0 ..= pos0 + t), else the union lists of qsa_tile_blocks (ustride entries per tile).
template <int KT, int VT>
__device__ void qsa_flash_impl(float *out, const float *q, const float *gate, const kv_u8 *kc,
                               const kv_u8 *vc, const unsigned int *ub, const unsigned int *um,
                               const unsigned int *ucount, unsigned int ustride, unsigned int pos0,
                               unsigned int n, unsigned int nh, unsigned int nkv,
                               unsigned long long krb, unsigned long long vrb, unsigned int kp) {
    extern __shared__ __align__(16) unsigned char fsm[];
    unsigned short *Qh = (unsigned short *)fsm;    // 32 × FA_QS
    unsigned short *KV = Qh + FA_ROWS * FA_QS;     // K: 64 × FA_QS, then Vᵀ: 256 × FA_VS
    unsigned short *Ph = KV + FA_KV_HALVES;        // 32 × FA_VS
    float *lg = (float *)(Ph + FA_ROWS * FA_VS);   // 32 × 65 logits
    float *rmax = lg + FA_ROWS * (FA_CELLS + 1);   // running max per row
    float *rsum = rmax + FA_ROWS;                  // running sum
    float *rfac = rsum + FA_ROWS;                  // rescale of this step
    int *cpos = (int *)(rfac + FA_ROWS);           // position of each cell (−1: none)
    unsigned int *cmask = (unsigned int *)(cpos + FA_CELLS);
    const unsigned int kvh = blockIdx.x, u = blockIdx.y;
    const unsigned int g = nh / nkv, qt = FA_ROWS / g, t0 = u * qt;
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int gq = lane >> 2, tq = lane & 3;
    const unsigned int tend = min(n, t0 + qt);  // tokens t0 .. tend
    const unsigned int plast = pos0 + tend - 1;
    const unsigned long long col = (unsigned long long)kvh * FA_HD;
    const unsigned int nb = ub ? ucount[u] : plast / kp + 1;
    const unsigned int bps = FA_CELLS / kp;
    // Q rows r = tt·g + hh, scaled by 1/√hd (1/16: exact).
    for (unsigned int i = tid; i < FA_ROWS * FA_HD / 2; i += blockDim.x) {
        const unsigned int r = i / (FA_HD / 2), d = 2 * (i % (FA_HD / 2));
        const unsigned int t = t0 + r / g, hh = r % g;
        float a = 0.0f, b = 0.0f;
        if (t < n) {
            const float *qr = q + (unsigned long long)t * nh * FA_HD + (unsigned long long)(kvh * g + hh) * FA_HD;
            a = qr[d] * (1.0f / 16.0f);
            b = qr[d + 1] * (1.0f / 16.0f);
        }
        *(unsigned int *)(Qh + r * FA_QS + d) = fa_pack(a, b);
    }
    if (tid < FA_ROWS) {
        rmax[tid] = NEG_INF;
        rsum[tid] = 0.0f;
    }
    // Accumulators: warp w owns query rows of m-tile (w & 1) and dims [(w >> 1)·64, +64).
    const unsigned int mt = warp & 1, nd0 = (warp >> 1) * 64;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    for (unsigned int b0 = 0; b0 < nb; b0 += bps) {
        __syncthreads();  // previous step consumed KV, Ph, rfac
        if (tid < FA_CELLS) {
            const unsigned int bi = b0 + tid / kp;
            int p = -1;
            unsigned int m = 0;
            if (bi < nb) {
                const unsigned int b = ub ? ub[(unsigned long long)u * ustride + bi] : bi;
                p = (int)(b * kp + tid % kp);
                m = ub ? um[(unsigned long long)u * ustride + bi] : 0xffffffffu;
                if ((unsigned int)p > plast) p = -1;  // past every token of the tile
            }
            cpos[tid] = p;
            cmask[tid] = m;
        }
        __syncthreads();
        // K rows of the cells (zero for none).
        for (unsigned int i = tid; i < FA_CELLS * FA_HD / 2; i += blockDim.x) {
            const unsigned int c = i / (FA_HD / 2), d = 2 * (i % (FA_HD / 2));
            const int p = cpos[c];
            float a = 0.0f, b = 0.0f;
            if (p >= 0) {
                a = kv_at<KT>(kc, krb, (unsigned long long)p, col + d);
                b = kv_at<KT>(kc, krb, (unsigned long long)p, col + d + 1);
            }
            *(unsigned int *)(KV + c * FA_QS + d) = fa_pack(a, b);
        }
        __syncthreads();
        // Logits: warp w computes m-tile (w & 1) × cells [(w >> 1)·16, +16) (two n-tiles).
        {
            const unsigned int nc0 = (warp >> 1) * 16;
            float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            const unsigned short *qa = Qh + (mt * 16 + gq) * FA_QS + 2 * tq;
#pragma unroll 4
            for (unsigned int kk = 0; kk < FA_HD / 16; ++kk) {
                const unsigned int a0 = *(const unsigned int *)(qa + kk * 16);
                const unsigned int a1 = *(const unsigned int *)(qa + 8 * FA_QS + kk * 16);
                const unsigned int a2 = *(const unsigned int *)(qa + kk * 16 + 8);
                const unsigned int a3 = *(const unsigned int *)(qa + 8 * FA_QS + kk * 16 + 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned short *kb = KV + (nc0 + j * 8 + gq) * FA_QS + kk * 16 + 2 * tq;
                    mma_f16(c[j], a0, a1, a2, a3, *(const unsigned int *)kb,
                            *(const unsigned int *)(kb + 8));
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned int r = mt * 16 + gq + (e >= 2 ? 8 : 0);
                    const unsigned int cc = nc0 + j * 8 + 2 * tq + (e & 1);
                    const unsigned int tt = r / g;
                    const int p = cpos[cc];
                    const bool ok = p >= 0 && t0 + tt < n && (unsigned int)p <= pos0 + t0 + tt &&
                                    ((cmask[cc] >> tt) & 1u);
                    lg[r * (FA_CELLS + 1) + cc] = ok ? c[j][e] : NEG_INF;
                }
        }
        __syncthreads();
        // Online softmax: warp w takes rows 4w .. 4w + 3, a lane two cells.
        for (unsigned int r = warp * 4; r < warp * 4 + 4; ++r) {
            const float l0 = lg[r * (FA_CELLS + 1) + lane], l1 = lg[r * (FA_CELLS + 1) + lane + 32];
            const float mx = warp_max(fmaxf(l0, l1));
            const float mold = rmax[r];
            const float mnew = fmaxf(mold, mx);
            float p0 = 0.0f, p1 = 0.0f, fac = 1.0f;
            if (mnew != NEG_INF) {
                p0 = l0 == NEG_INF ? 0.0f : expf(l0 - mnew);
                p1 = l1 == NEG_INF ? 0.0f : expf(l1 - mnew);
                fac = mold == NEG_INF ? 0.0f : expf(mold - mnew);
            }
            // The sum of the f16 values P·V actually uses.
            const unsigned short h0 = kv_f2h(p0), h1 = kv_f2h(p1);
            const float s = warp_sum(kv_h2f(h0) + kv_h2f(h1));
            Ph[r * FA_VS + lane] = h0;
            Ph[r * FA_VS + lane + 32] = h1;
            if (lane == 0) {
                rmax[r] = mnew;
                rsum[r] = rsum[r] * fac + s;
                rfac[r] = fac;
            }
        }
        __syncthreads();
        // Vᵀ of the cells (zero for none: masked cells have P = 0, but NaN · 0 would not be 0).
        for (unsigned int i = tid; i < FA_CELLS * FA_HD / 2; i += blockDim.x) {
            const unsigned int c = i % FA_CELLS, d = 2 * (i / FA_CELLS);
            const int p = cpos[c];
            float a = 0.0f, b = 0.0f;
            if (p >= 0) {
                a = kv_at<VT>(vc, vrb, (unsigned long long)p, col + d);
                b = kv_at<VT>(vc, vrb, (unsigned long long)p, col + d + 1);
            }
            KV[d * FA_VS + c] = kv_f2h(a);
            KV[(d + 1) * FA_VS + c] = kv_f2h(b);
        }
        __syncthreads();
        // acc = acc · fac + P · V.
        {
            const float f0 = rfac[mt * 16 + gq], f1 = rfac[mt * 16 + gq + 8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] *= f0;
                acc[i][1] *= f0;
                acc[i][2] *= f1;
                acc[i][3] *= f1;
            }
            const unsigned short *pa = Ph + (mt * 16 + gq) * FA_VS + 2 * tq;
#pragma unroll
            for (unsigned int kk = 0; kk < FA_CELLS / 16; ++kk) {
                const unsigned int a0 = *(const unsigned int *)(pa + kk * 16);
                const unsigned int a1 = *(const unsigned int *)(pa + 8 * FA_VS + kk * 16);
                const unsigned int a2 = *(const unsigned int *)(pa + kk * 16 + 8);
                const unsigned int a3 = *(const unsigned int *)(pa + 8 * FA_VS + kk * 16 + 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned short *vb = KV + (nd0 + i * 8 + gq) * FA_VS + kk * 16 + 2 * tq;
                    mma_f16(acc[i], a0, a1, a2, a3, *(const unsigned int *)vb,
                            *(const unsigned int *)(vb + 8));
                }
            }
        }
    }
    __syncthreads();
    // out = acc / sum · σ(gate).
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const unsigned int r = mt * 16 + gq + (e >= 2 ? 8 : 0);
            const unsigned int t = t0 + r / g, hh = r % g;
            if (t >= n) continue;
            const unsigned int dim = nd0 + i * 8 + 2 * tq + (e & 1);
            const unsigned long long o =
                (unsigned long long)t * nh * FA_HD + (unsigned long long)(kvh * g + hh) * FA_HD + dim;
            const float sm = rsum[r];
            out[o] = sm > 0.0f ? acc[i][e] / sm * sigmoidf_(gate[o]) : 0.0f;
        }
}

#define QSA_FLASH(NAME, KT, VT)                                                                 \
    extern "C" __global__ void __launch_bounds__(256) qsa_flash_##NAME(                           \
        float *out, const float *q, const float *gate, const kv_u8 *kc, const kv_u8 *vc,          \
        const unsigned int *ub, const unsigned int *um, const unsigned int *ucount,               \
        unsigned int ustride, unsigned int pos0, unsigned int n, unsigned int nh,                 \
        unsigned int nkv, unsigned long long krb, unsigned long long vrb, unsigned int kp) {      \
        qsa_flash_impl<KT, VT>(out, q, gate, kc, vc, ub, um, ucount, ustride, pos0, n, nh, nkv,   \
                               krb, vrb, kp);                                                     \
    }
QSA_FLASH(f32_f32, KV_F32, KV_F32)
QSA_FLASH(f16_f16, KV_F16, KV_F16)
QSA_FLASH(q8_0_q8_0, KV_Q8_0, KV_Q8_0)
QSA_FLASH(f16_q8_0, KV_F16, KV_Q8_0)
QSA_FLASH(q8_0_f16, KV_Q8_0, KV_F16)
QSA_FLASH(q4_0_q4_0, KV_Q4_0, KV_Q4_0)
QSA_FLASH(q8_0_q4_0, KV_Q8_0, KV_Q4_0)
QSA_FLASH(f16_q4_0, KV_F16, KV_Q4_0)
QSA_FLASH(q4_0_q8_0, KV_Q4_0, KV_Q8_0)
QSA_FLASH(q4_0_f16, KV_Q4_0, KV_F16)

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
QSA_ATTEND(q4_0_q4_0, KV_Q4_0, KV_Q4_0)
QSA_ATTEND(q8_0_q4_0, KV_Q8_0, KV_Q4_0)
QSA_ATTEND(f16_q4_0, KV_F16, KV_Q4_0)
QSA_ATTEND(q4_0_q8_0, KV_Q4_0, KV_Q8_0)
QSA_ATTEND(q4_0_f16, KV_Q4_0, KV_F16)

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

// Direct-indexed prefill MoE scatter-add (K2.1): y[toks[r]][c] += eo[r][c] * wts[r].
// Avoids allocating n × n_used × width gather/output buffers on large prefill batches.
extern "C" __global__ void moe_scatter_add(float *y, const float *eo, const unsigned int *toks,
                                           const float *wts, unsigned int width,
                                           unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long r = i / width;
        const unsigned int c = i % width;
        atomicAdd(&y[(unsigned long long)toks[r] * width + c], eo[i] * wts[r]);
    }
}

// Adds the shared expert output in-place: y[t][c] += so[t][c] * sigmoid(sg[t]).
extern "C" __global__ void moe_add_shared(float *y, const float *so, const float *sg,
                                          unsigned int width, unsigned long long total) {
    RUSTICO_FOR_EACH(i, total) {
        const unsigned long long t = i / width;
        y[i] += so[i] * sigmoidf_(sg[t]);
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
extern "C" __global__ void engram_conv(float *res, float *hist, float *hist_snap,
                                       const float *normed, const float *gated, const float *w,
                                       unsigned int width, unsigned int kernel, unsigned int dil,
                                       unsigned int hlen, unsigned int n) {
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
                if (hist_snap) {
                    float *dst = hist_snap + ((unsigned long long)t * width + c) * hlen;
                    for (unsigned int k = 0; k < hlen; ++k) dst[k] = hc[k];
                }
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

// Sets *flag = v for the host, after everything queued before it on the stream (the copies to
// mapped memory a spin-waiting host reads next: hostio::Readback).
extern "C" __global__ void signal_flag(volatile unsigned int *flag, unsigned int v) {
    __threadfence_system();
    *flag = v;
    __threadfence_system();
}

// MoE routing on GPU (K2): softmax with f64 sum (matching host::softmax), iterative top-`nu`
// selection with lower-index tie-break, and weight renormalization with WEIGHT_SUM_MIN = 1/16384
// floor (matching host::route). One block of 256 threads per token; requires ne <= 256, nu <= 32.
// Writes `out_idx` (n * nu u32) at `out_packed[0 .. n*nu]` and `out_wts` (n * nu f32 bits) at
// `out_packed[n*nu .. 2*n*nu]` so the host downloads both in a single small D2H copy.
extern "C" __global__ void moe_route_f32(unsigned int *out_packed, const float *logits,
                                         unsigned int n, unsigned int ne, unsigned int nu) {
    const unsigned int t = blockIdx.x;
    if (t >= n) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const float *row = logits + (unsigned long long)t * ne;

    __shared__ float s_max[8];
    __shared__ double s_sum[8];
    __shared__ float s_val[8];
    __shared__ unsigned int s_idx[8];
    __shared__ float s_sel[32];
    __shared__ unsigned int s_pick;

    float x = (tid < ne) ? row[tid] : NEG_INF;
    float mx = x;
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    }
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < 8) ? s_max[lane] : NEG_INF;
        for (int off = 4; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        }
        if (lane == 0) s_max[0] = mx;
    }
    __syncthreads();
    const float row_max = s_max[0];

    float ex = (tid < ne) ? expf(x - row_max) : 0.0f;
    double sm = (double)ex;
    for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_down_sync(0xffffffffu, sm, off);
    }
    if (lane == 0) s_sum[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        sm = (lane < 8) ? s_sum[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            sm += __shfl_down_sync(0xffffffffu, sm, off);
        }
        if (lane == 0) s_sum[0] = sm;
    }
    __syncthreads();
    const float inv = (float)(1.0 / s_sum[0]);
    float val = (tid < ne) ? (ex * inv) : NEG_INF;

    unsigned int *out_idx = out_packed + (unsigned long long)t * nu;
    float *out_wts =
        (float *)(out_packed + (unsigned long long)n * nu) + (unsigned long long)t * nu;

    for (unsigned int r = 0; r < nu; ++r) {
        float bv = val;
        unsigned int bi = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = bv;
            s_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? s_val[lane] : NEG_INF;
            bi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_pick = bi;
                s_sel[r] = bv;
                out_idx[r] = bi;
            }
        }
        __syncthreads();
        if (tid == s_pick) {
            val = NEG_INF;
        }
    }

    if (tid == 0) {
        double sel_sum = 0.0;
        for (unsigned int r = 0; r < nu; ++r) {
            sel_sum += (double)s_sel[r];
        }
        const float denom = fmaxf((float)sel_sum, 1.0f / 16384.0f);
        for (unsigned int r = 0; r < nu; ++r) {
            out_wts[r] = s_sel[r] / denom;
        }
    }
}

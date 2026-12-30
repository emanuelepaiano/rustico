// Kernels of the model blocks for SYCL: ports of crates/rustico-vulkan/shaders/*.comp (same maths,
// same summation order where it matters). Every function enqueues on the in-order queue of the
// context and returns at once; the host waits through rsycl_wait. Without oneAPI (RSYCL_STUB) each
// one returns 3: the block kernels have no host stub (D-042).
#include "dequant.h"
#include "rsycl.h"

#ifdef RSYCL_STUB

#define STUB(...) { return 3; }
int rsycl_copy(rsycl_ctx*, void*, const void*, size_t) STUB()
int rsycl_zero(rsycl_ctx*, void*, size_t) STUB()
int rsycl_rms_norm(rsycl_ctx*, const float*, const float*, float*, int, int, int, float) STUB()
int rsycl_swiglu(rsycl_ctx*, const float*, const float*, float*, int) STUB()
int rsycl_situ_split(rsycl_ctx*, const float*, float*, int, int, float, float) STUB()
int rsycl_rope(rsycl_ctx*, float*, const int32_t*, int, int, int, int, float, int, int, int, int, int) STUB()
int rsycl_hc(rsycl_ctx*, int, int, int, int, int, int, const float*, const float*, float*, float*) STUB()
int rsycl_hc_combine_norm(rsycl_ctx*, int, int, int, float, float*, const float*, const float*, const float*,
                          float*) STUB()
int rsycl_dn_conv(rsycl_ctx*, const float*, const float*, float*, float*, int, int, int, int, float*) STUB()
int rsycl_dn_l2(rsycl_ctx*, float*, int, int, int, float, int) STUB()
int rsycl_dn_delta(rsycl_ctx*, const float*, const float*, const float*, const float*, float*, float*, int, int, int,
                   int, int, int, const float*, const float*, int, int) STUB()
int rsycl_dn_conv_l2(rsycl_ctx*, const float*, const float*, float*, float*, float*, int, int, int, int, int, int,
                     float, float*) STUB()
int rsycl_dn_delta_norm_gate(rsycl_ctx*, const float*, const float*, const float*, const float*, const float*,
                             const float*, float*, float*, float*, int, int, int, int, int, int, int, float,
                             const float*, const float*, int, int) STUB()
int rsycl_dn_gate(rsycl_ctx*, float*, const float*, int, int, int, int) STUB()
int rsycl_qsa_split(rsycl_ctx*, const float*, const float*, float*, float*, int, int, float, int) STUB()
int rsycl_qsa_prep(rsycl_ctx*, const float*, const float*, const float*, const float*, const int32_t*, float*, float*,
                   float*, float*, float*, int, int, int, int, int, int, int, float, int, int, int, int, int, float,
                   int) STUB()
int rsycl_qsa_pool(rsycl_ctx*, const float*, const float*, float*, int, int, int, float, int) STUB()
int rsycl_qsa_scores(rsycl_ctx*, const float*, const float*, float*, int, int, int, int, int, int) STUB()
int rsycl_qsa_select(rsycl_ctx*, float*, uint32_t*, uint32_t*, int, int, int, int, int, int) STUB()
int rsycl_qsa_attend(rsycl_ctx*, const float*, const float*, const float*, const uint32_t*, const uint32_t*,
                     const float*, float*, float*, int, int, int, int, int, int, int) STUB()
int rsycl_moe_route(rsycl_ctx*, const float*, uint32_t*, float*, int, int, int) STUB()
int rsycl_topk_parts(rsycl_ctx*, const float*, float*, uint32_t*, int, int, int, int) STUB()
int rsycl_argmax_rows(rsycl_ctx*, const float*, float*, uint32_t*, uint32_t*, int, int, int) STUB()
int rsycl_matvec_ids(rsycl_ctx*, int, const void*, const float*, float*, const uint32_t*, int, int, int, int,
                     const uint32_t*) STUB()
int rsycl_moe_combine(rsycl_ctx*, const float*, const float*, const float*, const float*, float*, int, int, int,
                      int) STUB()
int rsycl_eg_gate(rsycl_ctx*, const float*, const float*, const float*, const float*, float*, int, int, float, int)
    STUB()
int rsycl_eg_mul(rsycl_ctx*, const float*, const float*, float*, int, int, int) STUB()
int rsycl_eg_conv(rsycl_ctx*, const float*, const float*, const float*, float*, float*, int, int, int, int, int, float*) STUB()

#else  // ---- SYCL ----------------------------------------------------------------------------------

#include <limits>
#include "ctx.h"

using sycl::nd_item;
using sycl::nd_range;
using sycl::range;

namespace {

constexpr size_t WG = 256;

inline size_t up(size_t n, size_t m) { return (n + m - 1) / m * m; }
inline float sigm(float v) { return 1.f / (1.f + sycl::exp(-v)); }
inline float silu(float v) { return v / (1.f + sycl::exp(-v)); }

template <int D>
inline float wg_sum(nd_item<D> it, float v) {
    return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
}
template <int D>
inline float wg_max(nd_item<D> it, float v) {
    return sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>());
}

// Enqueue `f` (a command-group function); 0 on success, 1 on a SYCL exception.
template <class F>
int run(rsycl_ctx* c, F&& f) {
    try {
        rsycl_rec(c, c->q.submit(f));
        return 0;
    } catch (...) {
        return 1;
    }
}

// One work-group of 256 per index of a 1-D grid of `groups`.
template <class F>
int wg1(rsycl_ctx* c, size_t groups, F kernel) {
    if (groups == 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), kernel);
    });
}

// One thread per item of `n`.
template <class F>
int items(rsycl_ctx* c, size_t n, F kernel) {
    if (n == 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(up(n, WG)), range<1>(WG)), kernel);
    });
}

}  // namespace

int rsycl_copy(rsycl_ctx* c, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    try {
        rsycl_rec(c, c->q.memcpy(dst, src, bytes));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_zero(rsycl_ctx* c, void* dst, size_t bytes) {
    if (bytes == 0) return 0;
    try {
        rsycl_rec(c, c->q.memset(dst, 0, bytes));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_rms_norm(rsycl_ctx* c, const float* x, const float* w, float* y, int rows, int ncols, int w_rows, float eps) {
    return wg1(c, (size_t)rows, [=](nd_item<1> it) {
        const size_t row = it.get_group(0), base = row * (size_t)ncols;
        const int lane = (int)it.get_local_id(0);
        float s = 0.f;
        for (int k = lane; k < ncols; k += (int)WG) s += x[base + k] * x[base + k];
        s = wg_sum(it, s);
        const float scale = 1.f / sycl::sqrt(s / (float)ncols + eps);
        const size_t wb = w_rows == 0 ? 0 : (row % (size_t)w_rows) * (size_t)ncols;
        for (int k = lane; k < ncols; k += (int)WG) y[base + k] = x[base + k] * scale * (w_rows == 0 ? 1.f : w[wb + k]);
    });
}

int rsycl_swiglu(rsycl_ctx* c, const float* g, const float* u, float* o, int n) {
    return items(c, (size_t)n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < (size_t)n) o[i] = g[i] / (1.f + sycl::exp(-g[i])) * u[i];
    });
}

int rsycl_situ_split(rsycl_ctx* c, const float* gu, float* o, int slots, int ff, float beta, float lb) {
    const size_t total = (size_t)slots * (size_t)ff;
    const float inv_beta = 1.f / beta;
    const float inv_lb = lb > 0.f ? 1.f / lb : 0.f;
    return items(c, total, [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t s = idx / (size_t)ff;
        const size_t i = idx % (size_t)ff;
        const float g = gu[s * (size_t)(2 * ff) + i];
        const float u = gu[s * (size_t)(2 * ff) + (size_t)ff + i];
        const float act = beta * sycl::tanh(g * inv_beta) / (1.f + sycl::exp(-g));
        const float lin = lb > 0.f ? lb * sycl::tanh(u * inv_lb) : u;
        o[idx] = act * lin;
    });
}

int rsycl_rope(rsycl_ctx* c, float* x, const int32_t* pos, int tokens, int heads, int head_dim, int n_dims,
               float theta_scale, int s0, int s1, int s2, int s3, int interleaved) {
    const uint32_t half_ = (uint32_t)n_dims / 2u;
    const size_t total = (size_t)tokens * heads * half_;
    return items(c, total, [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const uint32_t i = (uint32_t)(idx % half_);
        const size_t th = idx / half_;
        const size_t t = th / (size_t)heads;
        const uint32_t sect = (uint32_t)(s0 + s1 + s2 + s3);
        uint32_t k = 0;
        if (sect > 0) {
            const uint32_t sector = i % sect;
            if (interleaved) {
                if (sector % 3 == 1 && sector < 3u * (uint32_t)s1) k = 1;
                else if (sector % 3 == 2 && sector < 3u * (uint32_t)s2) k = 2;
                else if (sector % 3 == 0 && sector < 3u * (uint32_t)s0) k = 0;
                else k = 3;
            } else if (sector < (uint32_t)s0) k = 0;
            else if (sector < (uint32_t)(s0 + s1)) k = 1;
            else if (sector < (uint32_t)(s0 + s1 + s2)) k = 2;
            else k = 3;
        }
        float theta = (float)pos[4 * t + k];
        for (uint32_t j = 0; j < i; ++j) theta *= theta_scale;
        const float cs = sycl::cos(theta), sn = sycl::sin(theta);
        const size_t o = th * (size_t)head_dim;
        const float x0 = x[o + i], x1 = x[o + i + half_];
        x[o + i] = x0 * cs - x1 * sn;
        x[o + i + half_] = x0 * sn + x1 * cs;
    });
}

int rsycl_hc(rsycl_ctx* c, int mode, int n, int ne, int count, int low_rank, int down_rows, const float* x,
             const float* y, float* o, float* o2) {
    const size_t width = (size_t)ne * count;
    size_t total;
    switch (mode) {
        case 0:
        case 4: total = (size_t)n * width; break;
        case 1: total = (size_t)n * count * 2 * ne; break;
        case 2: total = (size_t)n * down_rows; break;
        default: total = (size_t)n * ne; break;
    }
    return items(c, total, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        if (mode == 0) {
            const size_t t = i / width, cc = (i % width) % (size_t)ne;
            o[i] = x[t * ne + cc];
        } else if (mode == 1) {
            const size_t row = i / (2 * (size_t)ne), cc = i % (2 * (size_t)ne);
            const size_t t = row / count, s = row % count;
            o[i] = cc < (size_t)ne ? x[t * ne + cc] : y[t * width + s * ne + (cc - ne)];
        } else if (mode == 2) {
            const size_t t = i / down_rows, r = i % down_rows;
            const float v = x[i] / (float)count;
            if (r < (size_t)low_rank) o[t * low_rank + r] = silu(v);
            else o2[t * count + (r - low_rank)] = v;
        } else if (mode == 3) {
            const size_t t = i / ne, cc = i % ne;
            float acc = 0.f;
            for (int s = 0; s < count; s++) {
                const float v = x[t * width + (size_t)s * ne + cc] * sigm(y[t * width + (size_t)s * ne + cc]);
                acc = s == 0 ? v : acc + v;
            }
            o[i] = acc * (1.f / (float)count);
        } else {
            const size_t t = i / width, s = (i % width) / ne, cc = i % ne;
            o[i] += x[t * ne + cc] * (2.f * sigm(y[t * count + s]));
        }
    });
}

// Fused HC combine (`res += out * 2*sigmoid(inject)`) + per-stream RMSNorm into `xn` in one pass.
// Keeps up to 16 elements/lane (`ne <= 4096`) in registers so `res` is read once; bit-identical to
// `rsycl_hc(mode=4)` followed by `rsycl_rms_norm`.
int rsycl_hc_combine_norm(rsycl_ctx* c, int n, int ne, int count, float eps, float* res, const float* out,
                          const float* inject, const float* w, float* xn) {
    const size_t width = (size_t)ne * (size_t)count;
    return wg1(c, (size_t)n * (size_t)count, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const size_t t = g / (size_t)count;
        const size_t s = g % (size_t)count;
        const int lane = (int)it.get_local_id(0);
        const float gate = 2.f * sigm(inject[t * (size_t)count + s]);
        const size_t base = t * width + s * (size_t)ne;
        const float* ob = out + t * (size_t)ne;
        const float* wb = w + s * (size_t)ne;
        float ss = 0.f;
        if (ne <= (int)WG * 16) {
            float reg[16];
            int k = 0;
            for (int cc = lane; cc < ne; cc += (int)WG, ++k) {
                const float v = res[base + cc] + ob[cc] * gate;
                res[base + cc] = v;
                reg[k] = v;
                ss += v * v;
            }
            const float sc = 1.f / sycl::sqrt(wg_sum(it, ss) / (float)ne + eps);
            k = 0;
            for (int cc = lane; cc < ne; cc += (int)WG, ++k) {
                xn[base + cc] = reg[k] * sc * wb[cc];
            }
        } else {
            for (int cc = lane; cc < ne; cc += (int)WG) {
                const float v = res[base + cc] + ob[cc] * gate;
                res[base + cc] = v;
                ss += v * v;
            }
            const float sc = 1.f / sycl::sqrt(wg_sum(it, ss) / (float)ne + eps);
            for (int cc = lane; cc < ne; cc += (int)WG) {
                xn[base + cc] = res[base + cc] * sc * wb[cc];
            }
        }
    });
}

int rsycl_dn_conv(rsycl_ctx* c, const float* qkvz, const float* w, float* st, float* o, int n, int ch, int stride, int k,
                  float* snap) {
    return items(c, (size_t)ch, [=](nd_item<1> it) {
        const size_t cc = it.get_global_id(0);
        if (cc >= (size_t)ch) return;
        const int k1 = k - 1;
        float s[8], wt[8];
        for (int i = 0; i < k1; i++) s[i] = st[cc * k1 + i];
        for (int i = 0; i < k; i++) wt[i] = w[cc * k + i];
        for (int t = 0; t < n; t++) {
            const float xv = qkvz[(size_t)t * stride + cc];
            float sum = 0.f;
            for (int i = 0; i < k1; i++) sum += s[i] * wt[i];
            sum += xv * wt[k1];
            o[(size_t)t * ch + cc] = sum / (1.f + sycl::exp(-sum));
            for (int i = 0; i + 1 < k1; i++) s[i] = s[i + 1];
            s[k1 - 1] = xv;
            if (snap)
                for (int i = 0; i < k1; i++) snap[((size_t)t * ch + cc) * k1 + i] = s[i];
        }
        for (int i = 0; i < k1; i++) st[cc * k1 + i] = s[i];
    });
}

int rsycl_dn_l2(rsycl_ctx* c, float* x, int heads, int hd, int ch, float eps, int n) {
    return wg1(c, (size_t)heads * n, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const size_t head = g % heads, t = g / heads;
        const size_t base = t * (size_t)ch + head * (size_t)hd;
        const int lane = (int)it.get_local_id(0);
        float s = 0.f;
        for (int k = lane; k < hd; k += (int)WG) s += x[base + k] * x[base + k];
        s = wg_sum(it, s);
        const float scale = 1.f / sycl::sqrt(s / (float)hd + eps / (float)hd) / sycl::sqrt((float)hd);
        for (int k = lane; k < hd; k += (int)WG) x[base + k] *= scale;
    });
}

int rsycl_dn_delta(rsycl_ctx* c, const float* conv, const float* ba, const float* dt_bias, const float* a, float* ssm,
                   float* o, int n, int n_v, int n_k, int hd, int ch, int qk, const float* prev_conv,
                   const float* prev_ba, int prev_n, int write_ssm) {
    const size_t groups = (size_t)n_v * hd / 4;
    if (groups == 0 || (n <= 0 && prev_n <= 0)) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * 128), range<1>(128)),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const uint32_t groups_per_head = (uint32_t)hd / 4;
            const size_t gid = it.get_group(0);
            const uint32_t hh = (uint32_t)(gid / groups_per_head);
            const uint32_t j = (uint32_t)(gid % groups_per_head) * 4 + (uint32_t)sg.get_group_id()[0];
            const uint32_t lane = (uint32_t)sg.get_local_id()[0];
            const uint32_t kh = hh % (uint32_t)n_k;
            const uint32_t reps = (uint32_t)hd / 32;
            const size_t row = ((size_t)hh * hd + j) * (size_t)hd;
            float m[8];
            for (uint32_t r = 0; r < reps; r++) m[r] = ssm[row + lane + 32 * r];
            const float dt_b = dt_bias[hh];
            const float a_h = a[hh];
            // Replay committed tokens from the previous verified pass in registers (no snapshot writes).
            for (int t = 0; t < prev_n; t++) {
                const size_t cb = (size_t)t * ch;
                const float sp = prev_ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                const float beta = 1.f / (1.f + sycl::exp(-prev_ba[(size_t)t * 2 * n_v + hh]));
                const float decay = sycl::exp(g);
                float dot_k = 0.f;
                for (uint32_t r = 0; r < reps; r++) {
                    m[r] *= decay;
                    dot_k += m[r] * prev_conv[cb + qk + (size_t)kh * hd + lane + 32 * r];
                }
                dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                const float delta = (prev_conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                for (uint32_t r = 0; r < reps; r++) {
                    m[r] += prev_conv[cb + qk + (size_t)kh * hd + lane + 32 * r] * delta;
                }
            }
            if (prev_n > 0 && !write_ssm) {
                for (uint32_t r = 0; r < reps; r++) ssm[row + lane + 32 * r] = m[r];
            }
            const float scale = 1.f / sycl::sqrt((float)hd);
            for (int t = 0; t < n; t++) {
                const size_t cb = (size_t)t * ch;
                const float sp = ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                const float beta = 1.f / (1.f + sycl::exp(-ba[(size_t)t * 2 * n_v + hh]));
                const float decay = sycl::exp(g);
                float dot_k = 0.f;
                for (uint32_t r = 0; r < reps; r++) {
                    m[r] *= decay;
                    dot_k += m[r] * conv[cb + qk + (size_t)kh * hd + lane + 32 * r];
                }
                dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                const float delta = (conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                float dot_q = 0.f;
                for (uint32_t r = 0; r < reps; r++) {
                    m[r] += conv[cb + qk + (size_t)kh * hd + lane + 32 * r] * delta;
                    dot_q += m[r] * conv[cb + (size_t)kh * hd + lane + 32 * r];
                }
                dot_q = sycl::reduce_over_group(sg, dot_q, sycl::plus<float>());
                if (lane == 0) o[((size_t)t * n_v + hh) * hd + j] = dot_q * scale;
            }
            if (write_ssm) {
                for (uint32_t r = 0; r < reps; r++) ssm[row + lane + 32 * r] = m[r];
            }
        });
    });
}

int rsycl_dn_gate(rsycl_ctx* c, float* y, const float* z, int n, int vd, int stride, int off) {
    const size_t total = (size_t)n * vd;
    return items(c, total, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const size_t t = i / vd, cc = i % vd;
        y[i] *= 1.f / (1.f + sycl::exp(-z[t * stride + off + cc]));
    });
}

// S2.1 fused DeltaNet conv1d + SiLU + per-head L2 norm on Q/K (+ optional snap & log_conv write).
// One WG of `hd` threads per `hd`-channel block (`ch / hd` groups): Q/K heads L2-normalize in registers
// without ever writing/re-reading intermediate conv outputs.
int rsycl_dn_conv_l2(rsycl_ctx* c, const float* qkvz, const float* w, float* st, float* o, float* log_conv, int n,
                     int ch, int stride, int k, int qk_heads, int hd, float eps, float* snap) {
    if (n <= 0 || ch <= 0 || hd <= 0 || (ch % hd) != 0 || hd > 256) return 2;
    const size_t groups = (size_t)(ch / hd);
    // S3.1: in prefill (`n > 8 && !snap`), all `n` tokens are independent given `st` (read-only) and `qkvz`,
    // so run `n * groups` WGs in parallel (1 barrier per WG instead of `n` serial barriers), then update `st`.
    if (n > 8 && !snap) {
        const int k1 = k - 1;
        const int e1 = run(c, [&](sycl::handler& h) {
            h.parallel_for(nd_range<1>(range<1>((size_t)n * groups * (size_t)hd), range<1>((size_t)hd)),
                           [=](nd_item<1> it) {
                               const size_t gid = it.get_group(0);
                               const int t = (int)(gid / groups);
                               const size_t g = gid % groups;
                               const size_t lane = it.get_local_id(0);
                               const size_t cc = g * (size_t)hd + lane;
                               const bool do_l2 = (int)g < qk_heads;
                               float sum = 0.f;
                               for (int i = 0; i < k; ++i) {
                                   const int src_t = t - (k1 - i);
                                   const float xv = (src_t < 0) ? st[cc * k1 + (k1 + src_t)]
                                                                : qkvz[(size_t)src_t * stride + cc];
                                   sum += xv * w[cc * k + i];
                               }
                               float v = sum / (1.f + sycl::exp(-sum));
                               if (do_l2) {
                                   const float ss = wg_sum(it, v * v);
                                   const float sc =
                                       1.f / sycl::sqrt(ss / (float)hd + eps / (float)hd) / sycl::sqrt((float)hd);
                                   v *= sc;
                               }
                               const size_t dst = (size_t)t * ch + cc;
                               o[dst] = v;
                               if (log_conv) log_conv[dst] = v;
                           });
        });
        if (e1) return e1;
        return items(c, (size_t)ch, [=](nd_item<1> it) {
            const size_t cc = it.get_global_id(0);
            if (cc >= (size_t)ch) return;
            for (int i = 0; i < k1; ++i) {
                const int src_t = n - k1 + i;
                st[cc * k1 + i] = qkvz[(size_t)src_t * stride + cc];
            }
        });
    }
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * (size_t)hd), range<1>((size_t)hd)), [=](nd_item<1> it) {
            const size_t g = it.get_group(0);
            const size_t lane = it.get_local_id(0);
            const size_t cc = g * (size_t)hd + lane;
            const bool do_l2 = (int)g < qk_heads;
            const int k1 = k - 1;
            float s[8], wt[8];
            for (int i = 0; i < k1; ++i) s[i] = st[cc * k1 + i];
            for (int i = 0; i < k; ++i) wt[i] = w[cc * k + i];
            for (int t = 0; t < n; ++t) {
                const float xv = qkvz[(size_t)t * stride + cc];
                float sum = 0.f;
                for (int i = 0; i < k1; ++i) sum += s[i] * wt[i];
                sum += xv * wt[k1];
                float v = sum / (1.f + sycl::exp(-sum));
                for (int i = 0; i + 1 < k1; ++i) s[i] = s[i + 1];
                s[k1 - 1] = xv;
                if (snap) {
                    for (int i = 0; i < k1; ++i) snap[((size_t)t * ch + cc) * k1 + i] = s[i];
                }
                if (do_l2) {
                    const float ss = wg_sum(it, v * v);
                    const float sc = 1.f / sycl::sqrt(ss / (float)hd + eps / (float)hd) / sycl::sqrt((float)hd);
                    v *= sc;
                }
                const size_t dst = (size_t)t * ch + cc;
                o[dst] = v;
                if (log_conv) log_conv[dst] = v;
            }
            for (int i = 0; i < k1; ++i) st[cc * k1 + i] = s[i];
        });
    });
}

// S2.1 high-bandwidth DeltaNet lazy recurrence + fused RMSNorm + sigmoid(z) gate (2 fast kernels):
//   1) `float4`-coalesced recurrence (`1024` WGs x `128` threads = 51 WGs/Xe-core, 4 floats/lane = zero spill,
//      single 128-byte coalesced load+store per sub-group -> ~10 us/layer vs 23.7 us single-WG).
//   2) Fused `rms_norm + sigmoid(z)` gate (`n * n_v` WGs of `hd` threads, ~1.8 us/layer, replaces 2 launches).
int rsycl_dn_delta_norm_gate(rsycl_ctx* c, const float* conv, const float* ba, const float* qkvz, const float* dt_bias,
                             const float* a, const float* norm_w, float* ssm, float* normed, float* log_ba, int n,
                             int n_v, int n_k, int hd, int ch, int qk, int stride, float eps, const float* prev_conv,
                             const float* prev_ba, int prev_n, int write_ssm) {
    if ((n <= 0 && prev_n <= 0) || n_v <= 0 || hd <= 0 || (hd % 32) != 0 || hd > 256) return 2;
    const size_t groups = (size_t)n_v * (size_t)hd / 4;
    const int e1 = run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * 128), range<1>(128)),
                       [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           auto sg = it.get_sub_group();
                           const uint32_t groups_per_head = (uint32_t)hd / 4;
                           const size_t gid = it.get_group(0);
                           const uint32_t hh = (uint32_t)(gid / groups_per_head);
                           const uint32_t j = (uint32_t)(gid % groups_per_head) * 4 + (uint32_t)sg.get_group_id()[0];
                           const uint32_t lane = (uint32_t)sg.get_local_id()[0];
                           const uint32_t kh = hh % (uint32_t)n_k;
                           const size_t row = ((size_t)hh * hd + j) * (size_t)hd;
                           const float dt_b = dt_bias[hh];
                           const float a_h = a[hh];

                           if (hd == 128) {
                               // Coalesced float4 path: 32 lanes * 4 floats = 128 contiguous floats = 1 transaction!
                               sycl::float4* ssm4 = reinterpret_cast<sycl::float4*>(ssm + row);
                               sycl::float4 m = ssm4[lane];
                               for (int t = 0; t < prev_n; ++t) {
                                   const size_t cb = (size_t)t * ch;
                                   const float sp = prev_ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                                   const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                                   const float beta = 1.f / (1.f + sycl::exp(-prev_ba[(size_t)t * 2 * n_v + hh]));
                                   const float decay = sycl::exp(g);
                                   const sycl::float4 kv =
                                       reinterpret_cast<const sycl::float4*>(prev_conv + cb + qk + (size_t)kh * hd)[lane];
                                   m *= decay;
                                   float dot_k = m.x() * kv.x() + m.y() * kv.y() + m.z() * kv.z() + m.w() * kv.w();
                                   dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                                   const float delta =
                                       (prev_conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                                   m += kv * delta;
                               }
                               if (prev_n > 0 && !write_ssm) ssm4[lane] = m;
                               const float scale = 1.f / sycl::sqrt((float)hd);
                               for (int t = 0; t < n; ++t) {
                                   const size_t cb = (size_t)t * ch;
                                   const float sp = ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                                   const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                                   const float beta = 1.f / (1.f + sycl::exp(-ba[(size_t)t * 2 * n_v + hh]));
                                   const float decay = sycl::exp(g);
                                   if (log_ba && j == 0 && lane == 0) {
                                       log_ba[(size_t)t * 2 * n_v + hh] = ba[(size_t)t * 2 * n_v + hh];
                                       log_ba[(size_t)t * 2 * n_v + n_v + hh] = ba[(size_t)t * 2 * n_v + n_v + hh];
                                   }
                                   const sycl::float4 kv =
                                       reinterpret_cast<const sycl::float4*>(conv + cb + qk + (size_t)kh * hd)[lane];
                                   const sycl::float4 qv =
                                       reinterpret_cast<const sycl::float4*>(conv + cb + (size_t)kh * hd)[lane];
                                   m *= decay;
                                   float dot_k = m.x() * kv.x() + m.y() * kv.y() + m.z() * kv.z() + m.w() * kv.w();
                                   dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                                   const float delta =
                                       (conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                                   m += kv * delta;
                                   float dot_q = m.x() * qv.x() + m.y() * qv.y() + m.z() * qv.z() + m.w() * qv.w();
                                   dot_q = sycl::reduce_over_group(sg, dot_q, sycl::plus<float>());
                                   if (lane == 0) normed[((size_t)t * n_v + hh) * hd + j] = dot_q * scale;
                               }
                               if (write_ssm) ssm4[lane] = m;
                           } else {
                               const uint32_t reps = (uint32_t)hd / 32;
                               float m[8];
                               for (uint32_t r = 0; r < reps; ++r) m[r] = ssm[row + lane + 32 * r];
                               for (int t = 0; t < prev_n; ++t) {
                                   const size_t cb = (size_t)t * ch;
                                   const float sp = prev_ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                                   const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                                   const float beta = 1.f / (1.f + sycl::exp(-prev_ba[(size_t)t * 2 * n_v + hh]));
                                   const float decay = sycl::exp(g);
                                   float dot_k = 0.f;
                                   for (uint32_t r = 0; r < reps; ++r) {
                                       m[r] *= decay;
                                       dot_k += m[r] * prev_conv[cb + qk + (size_t)kh * hd + lane + 32 * r];
                                   }
                                   dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                                   const float delta =
                                       (prev_conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                                   for (uint32_t r = 0; r < reps; ++r)
                                       m[r] += prev_conv[cb + qk + (size_t)kh * hd + lane + 32 * r] * delta;
                               }
                               if (prev_n > 0 && !write_ssm) {
                                   for (uint32_t r = 0; r < reps; ++r) ssm[row + lane + 32 * r] = m[r];
                               }
                               const float scale = 1.f / sycl::sqrt((float)hd);
                               for (int t = 0; t < n; ++t) {
                                   const size_t cb = (size_t)t * ch;
                                   const float sp = ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                                   const float g = (sp > 20.f ? sp : sycl::log(1.f + sycl::exp(sp))) * a_h;
                                   const float beta = 1.f / (1.f + sycl::exp(-ba[(size_t)t * 2 * n_v + hh]));
                                   const float decay = sycl::exp(g);
                                   if (log_ba && j == 0 && lane == 0) {
                                       log_ba[(size_t)t * 2 * n_v + hh] = ba[(size_t)t * 2 * n_v + hh];
                                       log_ba[(size_t)t * 2 * n_v + n_v + hh] = ba[(size_t)t * 2 * n_v + n_v + hh];
                                   }
                                   float dot_k = 0.f;
                                   for (uint32_t r = 0; r < reps; ++r) {
                                       m[r] *= decay;
                                       dot_k += m[r] * conv[cb + qk + (size_t)kh * hd + lane + 32 * r];
                                   }
                                   dot_k = sycl::reduce_over_group(sg, dot_k, sycl::plus<float>());
                                   const float delta =
                                       (conv[cb + 2 * (size_t)qk + (size_t)hh * hd + j] - dot_k) * beta;
                                   float dot_q = 0.f;
                                   for (uint32_t r = 0; r < reps; ++r) {
                                       m[r] += conv[cb + qk + (size_t)kh * hd + lane + 32 * r] * delta;
                                       dot_q += m[r] * conv[cb + (size_t)kh * hd + lane + 32 * r];
                                   }
                                   dot_q = sycl::reduce_over_group(sg, dot_q, sycl::plus<float>());
                                   if (lane == 0) normed[((size_t)t * n_v + hh) * hd + j] = dot_q * scale;
                               }
                               if (write_ssm) {
                                   for (uint32_t r = 0; r < reps; ++r) ssm[row + lane + 32 * r] = m[r];
                               }
                           }
                       });
    });
    if (e1 != 0 || n <= 0) return e1;
    // Fused in-place RMSNorm + sigmoid(z) gate across `n * n_v` heads (`hd` threads per WG).
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>((size_t)n * (size_t)n_v * (size_t)hd), range<1>((size_t)hd)),
                       [=](nd_item<1> it) {
                           const size_t g = it.get_group(0);
                           const size_t t = g / (size_t)n_v;
                           const size_t hh = g % (size_t)n_v;
                           const size_t j = it.get_local_id(0);
                           const size_t idx = (t * (size_t)n_v + hh) * (size_t)hd + j;
                           const float ov = normed[idx];
                           const float ss = wg_sum(it, ov * ov);
                           const float nsc = 1.f / sycl::sqrt(ss / (float)hd + eps);
                           const float zv = qkvz[t * (size_t)stride + (size_t)ch + hh * (size_t)hd + j];
                           normed[idx] = ov * nsc * norm_w[j] * (1.f / (1.f + sycl::exp(-zv)));
                       });
    });
}

int rsycl_qsa_split(rsycl_ctx* c, const float* qg, const float* w, float* q, float* gate, int n_head, int hd, float eps, int n) {
    return wg1(c, (size_t)n_head * n, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const size_t hh = g % n_head, t = g / n_head;
        const size_t src = (t * n_head + hh) * 2 * (size_t)hd, dst = (t * n_head + hh) * (size_t)hd;
        const int lane = (int)it.get_local_id(0);
        float s = 0.f;
        for (int k = lane; k < hd; k += (int)WG) s += qg[src + k] * qg[src + k];
        s = wg_sum(it, s);
        const float scale = 1.f / sycl::sqrt(s / (float)hd + eps);
        for (int k = lane; k < hd; k += (int)WG) {
            q[dst + k] = qg[src + k] * scale * w[k];
            gate[dst + k] = qg[src + hd + k];
        }
    });
}

// S2.2 fused QSA prep: replaces qsa_split + rope(q) + rms_norm(k) + rope(k) + 3 copies (7 launches -> 1).
int rsycl_qsa_prep(rsycl_ctx* c, const float* qg, const float* q_norm, const float* kvi, const float* k_norm,
                   const int32_t* pos, float* q, float* gate, float* k_dst, float* v_dst, float* raw_dst, int n_head,
                   int n_kv, int hd, int ihd, int kvi_stride, int pos0, int n_dims, float theta_scale, int s0, int s1,
                   int s2, int s3, int interleaved, float eps, int n) {
    if (n <= 0 || hd > (int)WG) return n <= 0 ? 0 : 2;
    const int kvd = n_kv * hd;
    const int per_tok = n_head + n_kv + 2;
    const uint32_t half_ = (uint32_t)n_dims / 2u;
    const uint32_t sect = (uint32_t)(s0 + s1 + s2 + s3);
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(range<1>(WG), h);
        h.parallel_for(nd_range<1>(range<1>((size_t)n * (size_t)per_tok * WG), range<1>(WG)), [=](nd_item<1> it) {
            const size_t g = it.get_group(0);
            const size_t t = g / (size_t)per_tok;
            const int role = (int)(g % (size_t)per_tok);
            const int lane = (int)it.get_local_id(0);
            auto apply_rope_and_store = [&](float* dst_row) {
                sycl::group_barrier(it.get_group());
                if ((uint32_t)lane < half_) {
                    const uint32_t i = (uint32_t)lane;
                    uint32_t k = 0;
                    if (sect > 0) {
                        const uint32_t sector = i % sect;
                        if (interleaved) {
                            if (sector % 3 == 1 && sector < 3u * (uint32_t)s1) k = 1;
                            else if (sector % 3 == 2 && sector < 3u * (uint32_t)s2) k = 2;
                            else if (sector % 3 == 0 && sector < 3u * (uint32_t)s0) k = 0;
                            else k = 3;
                        } else if (sector < (uint32_t)s0) k = 0;
                        else if (sector < (uint32_t)(s0 + s1)) k = 1;
                        else if (sector < (uint32_t)(s0 + s1 + s2)) k = 2;
                        else k = 3;
                    }
                    float theta = (float)pos[4 * t + k];
                    for (uint32_t j = 0; j < i; ++j) theta *= theta_scale;
                    const float cs = sycl::cos(theta), sn = sycl::sin(theta);
                    const float x0 = sm[i], x1 = sm[i + half_];
                    dst_row[i] = x0 * cs - x1 * sn;
                    dst_row[i + half_] = x0 * sn + x1 * cs;
                }
                if (lane >= (int)(2 * half_) && lane < hd) {
                    dst_row[lane] = sm[lane];
                }
            };
            if (role < n_head) {
                const size_t hh = (size_t)role;
                const size_t src = (t * (size_t)n_head + hh) * 2 * (size_t)hd;
                const size_t dst = (t * (size_t)n_head + hh) * (size_t)hd;
                const float v = (lane < hd) ? qg[src + lane] : 0.f;
                const float s = wg_sum(it, v * v);
                const float sc = 1.f / sycl::sqrt(s / (float)hd + eps);
                if (lane < hd) {
                    sm[lane] = v * sc * q_norm[lane];
                    gate[dst + lane] = qg[src + hd + lane];
                }
                apply_rope_and_store(q + dst);
            } else if (role < n_head + n_kv) {
                const size_t kh = (size_t)(role - n_head);
                const float* kr = kvi + t * (size_t)kvi_stride + kh * (size_t)hd;
                const float v = (lane < hd) ? kr[lane] : 0.f;
                const float s = wg_sum(it, v * v);
                const float sc = 1.f / sycl::sqrt(s / (float)hd + eps);
                if (lane < hd) sm[lane] = v * sc * k_norm[lane];
                apply_rope_and_store(k_dst + ((size_t)pos0 + t) * (size_t)kvd + kh * (size_t)hd);
            } else if (role == n_head + n_kv) {
                const float* vr = kvi + t * (size_t)kvi_stride + (size_t)kvd;
                float* vd = v_dst + ((size_t)pos0 + t) * (size_t)kvd;
                for (int i = lane; i < kvd; i += (int)WG) vd[i] = vr[i];
            } else {
                const float* ir = kvi + t * (size_t)kvi_stride + 2 * (size_t)kvd;
                float* rd_out = raw_dst + ((size_t)pos0 + t) * (size_t)ihd;
                for (int i = lane; i < ihd; i += (int)WG) rd_out[i] = ir[i];
            }
        });
    });
}

int rsycl_qsa_pool(rsycl_ctx* c, const float* raw, const float* w, float* o, int first, int kpool, int ihd, float eps, int blocks) {
    return wg1(c, (size_t)blocks, [=](nd_item<1> it) {
        const size_t b = it.get_group(0);
        const int d = (int)it.get_local_id(0);
        const size_t row0 = (first + b) * (size_t)kpool;
        float v = 0.f;
        if (d < ihd) {
            v = raw[row0 * ihd + d];
            for (int m = 1; m < kpool; m++) v += raw[(row0 + m) * ihd + d];
            v *= 1.f / (float)kpool;
        }
        const float s = wg_sum(it, v * v);
        const float scale = 1.f / sycl::sqrt(s / (float)ihd + eps);
        if (d < ihd) o[b * ihd + d] = v * scale * w[d];
    });
}

int rsycl_qsa_scores(rsycl_ctx* c, const float* q, const float* pooled, float* scores, int pos0, int idx_heads, int ihd,
                     int kpool, int nbmax, int n) {
    if (nbmax <= 0 || n <= 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<2>(range<2>((size_t)nbmax * 32, (size_t)n), range<2>(32, 1)),
                       [=](nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const size_t b = it.get_group(0), t = it.get_group(1);
            const size_t pos = (size_t)pos0 + t;
            if (b >= (pos + 1) / (size_t)kpool) return;
            const uint32_t lane = (uint32_t)sg.get_local_id()[0];
            const float wgt = 1.f / sycl::sqrt((float)ihd);
            float score = 0.f;
            for (int hh = 0; hh < idx_heads; hh++) {
                float d = 0.f;
                for (int i = (int)lane; i < ihd; i += 32) d += q[(t * idx_heads + hh) * (size_t)ihd + i] * pooled[b * ihd + i];
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                score += sycl::fmax(d, 0.f) * wgt;
            }
            if (lane == 0) scores[t * (size_t)nbmax + b] = score;
        });
    });
}

// Order-preserving key of a float: larger floats give larger unsigned keys.
inline uint32_t sel_key(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Top n_top = top_k / kpool blocks of each token by score (ties: the lowest blocks), as a radix
// select on the 32-bit keys (4 passes of 8 bits over a local histogram) and a compaction with a
// prefix scan: the selected blocks come out in ascending order, then the token's incomplete block
// (the tail, newest cell first). Ported from `qsa_select` in crates/rustico-cuda/kernels/blocks.cu.
// A work-group of 256 per token; decode and n-token verification give the same cells per token.
int rsycl_qsa_select(rsycl_ctx* c, float* scores, uint32_t* cells, uint32_t* count, int pos0, int kpool, int top_k,
                     int nbmax, int stride, int n) {
    if (n <= 0) return 0;
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(range<1>(256), h);
        sycl::local_accessor<uint32_t, 1> sh(range<1>(2), h);
        h.parallel_for(nd_range<1>(range<1>((size_t)n * WG), range<1>(WG)), [=](nd_item<1> it) {
            auto grp = it.get_group();
            const size_t t = it.get_group(0);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const uint32_t pos = (uint32_t)pos0 + (uint32_t)t;
            const uint32_t kp = (uint32_t)kpool;
            const uint32_t visible = (pos + 1) / kp;
            const uint32_t n_top = (uint32_t)top_k / kp;
            const float* sc = scores + t * (size_t)nbmax;
            uint32_t* out = cells + t * (size_t)stride;
            const bool all = visible <= n_top;
            uint32_t thr = 0, k_eq = 0;
            if (!all) {
                uint32_t prefix = 0, mask = 0, k = n_top;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[lane] = 0;  // WG == 256 bins
                    sycl::group_barrier(grp);
                    for (uint32_t b = lane; b < visible; b += (uint32_t)WG) {
                        const uint32_t key = sel_key(sc[b]);
                        if ((key & mask) == prefix) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                a(hist[(key >> shift) & 255u]);
                            a.fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(grp);
                    if (lane == 0) {
                        uint32_t cum = 0, d = 255;
                        for (;; --d) {
                            if (cum + hist[d] >= k || d == 0) break;
                            cum += hist[d];
                        }
                        sh[0] = k - cum;
                        sh[1] = prefix | (d << shift);
                    }
                    sycl::group_barrier(grp);
                    k = sh[0];
                    prefix = sh[1];
                    mask |= 255u << shift;
                    sycl::group_barrier(grp);
                }
                thr = prefix;
                k_eq = k;  // blocks equal to thr to keep, the lowest first
            }
            uint32_t base = 0, eq_seen = 0;
            for (uint32_t b0 = 0; b0 < visible; b0 += (uint32_t)WG) {
                const uint32_t b = b0 + lane;
                const bool in = b < visible;
                const uint32_t key = in ? sel_key(sc[b]) : 0u;
                const uint32_t eq = (!all && in && key == thr) ? 1u : 0u;
                const uint32_t eq_pre = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<uint32_t>());
                const uint32_t eq_tot = sycl::reduce_over_group(grp, eq, sycl::plus<uint32_t>());
                const bool sel = in && (all || key > thr || (eq && eq_seen + eq_pre < k_eq));
                const uint32_t one = sel ? 1u : 0u;
                const uint32_t at = sycl::exclusive_scan_over_group(grp, one, sycl::plus<uint32_t>());
                const uint32_t sel_tot = sycl::reduce_over_group(grp, one, sycl::plus<uint32_t>());
                if (sel)
                    for (uint32_t j = 0; j < kp; j++) out[(base + at) * kp + j] = b * kp + j;
                base += sel_tot;
                eq_seen += eq_tot;
            }
            const uint32_t ntail = (pos + 1) % kp;
            for (uint32_t j = lane; j < ntail; j += (uint32_t)WG) out[base * kp + j] = pos - j;
            if (lane == 0) count[t] = base * kp + ntail;
        });
    });
}

// Attention over the selected cells in parts (ported from `qsa_attend_part_*` and
// `qsa_attend_combine` in crates/rustico-cuda/kernels/blocks.cu). Work-group (kv head, token,
// part): the g = n_head / n_kv query heads of a KV head share every K/V row it reads. A part
// covers `per` cells (a multiple of ATT_CHUNK), walked ATT_CHUNK at a time with an online
// softmax: a sub-group per cell computes the g logits from a K row read once, contiguously; a
// sub-group per head keeps its (m, s, acc) and accumulates the V rows staged ATT_TILE at a time in
// local memory. part[((t·nh + h)·nsplit + j)·(hd + 2)] = acc (hd), m, s. The split of a token's
// cells depends only on nsplit, so a token gives the same bits in decode and in verification as
// long as the backend picks the same nsplit (it does for n ≤ its threshold).
constexpr uint32_t ATT_CHUNK = 32, ATT_TILE = 16, ATT_HD = 256, ATT_G = 8;

int rsycl_qsa_attend(rsycl_ctx* c, const float* q, const float* kc, const float* vc, const uint32_t* cells,
                     const uint32_t* count, const float* gate, float* o, float* part, int n_head, int n_kv, int hd,
                     int stride, int nsplit, int n, int dense_pos0) {
    if (n <= 0) return 0;
    const int g = n_head / n_kv;
    if (hd > (int)ATT_HD || hd % 32 || g > (int)ATT_G || nsplit < 1 || nsplit > 1024) return 2;
    const uint32_t per = (uint32_t)(((stride + nsplit - 1) / nsplit + ATT_CHUNK - 1) / ATT_CHUNK * ATT_CHUNK);
    const int e1 = run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 2> qs(range<2>(ATT_G, ATT_HD), h);
        sycl::local_accessor<float, 2> lg(range<2>(ATT_G, ATT_CHUNK), h);
        sycl::local_accessor<float, 2> tile(range<2>(ATT_TILE, ATT_HD), h);
        sycl::local_accessor<uint32_t, 1> rows(range<1>(ATT_CHUNK), h);
        h.parallel_for(nd_range<3>(range<3>((size_t)nsplit, (size_t)n, (size_t)n_kv * WG), range<3>(1, 1, WG)),
                       [=](nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            const uint32_t j = (uint32_t)it.get_group(0), t = (uint32_t)it.get_group(1);
            const uint32_t kvh = (uint32_t)it.get_group(2);
            const uint32_t tid = (uint32_t)it.get_local_id(2);
            const uint32_t w = (uint32_t)sg.get_group_id()[0], lane = (uint32_t)sg.get_local_id()[0];
            const uint32_t nw = (uint32_t)WG / 32, gg = (uint32_t)g, uhd = (uint32_t)hd, nd = uhd / 32;
            const uint32_t nh = (uint32_t)n_head, h0 = kvh * gg;
            const size_t kvd = (size_t)n_kv * hd, col = (size_t)kvh * hd;
            const uint32_t nc = (dense_pos0 >= 0) ? ((uint32_t)dense_pos0 + t + 1u) : count[t];
            const uint32_t c0 = sycl::min(j * per, nc), c1 = sycl::min(nc, c0 + per);
            const bool head = w < gg;
            float m = -3.4e38f, s = 0.f;
            float acc[ATT_HD / 32];
            for (uint32_t k = 0; k < ATT_HD / 32; k++) acc[k] = 0.f;
            for (uint32_t i = tid; i < gg * uhd; i += (uint32_t)WG)
                qs[i / uhd][i % uhd] = q[((size_t)t * nh + h0) * uhd + i];
            const float scale = 1.f / sycl::sqrt((float)hd);
            for (uint32_t cb = c0; cb < c1; cb += ATT_CHUNK) {
                const uint32_t len = sycl::min(ATT_CHUNK, c1 - cb);
                if (tid < len) rows[tid] = (dense_pos0 >= 0) ? (cb + tid) : cells[(size_t)t * stride + cb + tid];
                sycl::group_barrier(grp);  // rows, qs; the previous chunk's lg and tile are consumed
                // logits: a sub-group per cell, the g heads at once
                for (uint32_t ci = w; ci < len; ci += nw) {
                    const float* kr = kc + (size_t)rows[ci] * kvd + col;
                    float kv[ATT_HD / 32];
                    for (uint32_t k = 0; k < ATT_HD / 32; k++) kv[k] = k < nd ? kr[lane + 32 * k] : 0.f;
                    for (uint32_t hh = 0; hh < ATT_G; hh++) {
                        if (hh >= gg) break;
                        float d = 0.f;
                        for (uint32_t k = 0; k < ATT_HD / 32; k++)
                            if (k < nd) d += qs[hh][lane + 32 * k] * kv[k];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        if (lane == 0) lg[hh][ci] = d * scale;
                    }
                }
                sycl::group_barrier(grp);
                // online softmax of the chunk, a sub-group per head (its own row of lg)
                if (head) {
                    float cm = -3.4e38f;
                    for (uint32_t ci = lane; ci < len; ci += 32) cm = sycl::fmax(cm, lg[w][ci]);
                    cm = sycl::reduce_over_group(sg, cm, sycl::maximum<float>());
                    const float mn = sycl::fmax(m, cm);
                    const float r = sycl::exp(m - mn);
                    s *= r;
                    for (uint32_t k = 0; k < ATT_HD / 32; k++) acc[k] *= r;
                    float cs = 0.f;
                    for (uint32_t ci = lane; ci < len; ci += 32) {
                        const float e = sycl::exp(lg[w][ci] - mn);
                        lg[w][ci] = e;
                        cs += e;
                    }
                    s += sycl::reduce_over_group(sg, cs, sycl::plus<float>());
                    m = mn;
                }
                // values, ATT_TILE rows at a time
                for (uint32_t tb = 0; tb < len; tb += ATT_TILE) {
                    const uint32_t tn = sycl::min(ATT_TILE, len - tb);
                    sycl::group_barrier(grp);  // the previous tile is consumed; lg holds e
                    const uint32_t rpp = (uint32_t)WG / uhd, r0 = tid / uhd, i = tid % uhd;
                    if (r0 < rpp)
                        for (uint32_t r = r0; r < tn; r += rpp) tile[r][i] = vc[(size_t)rows[tb + r] * kvd + col + i];
                    sycl::group_barrier(grp);
                    if (head)
                        for (uint32_t ci = 0; ci < tn; ci++) {
                            const float e = lg[w][tb + ci];
                            for (uint32_t k = 0; k < ATT_HD / 32; k++)
                                if (k < nd) acc[k] += e * tile[ci][lane + 32 * k];
                        }
                }
            }
            if (head) {
                float* pt = part + (((size_t)t * nh + h0 + w) * (size_t)nsplit + j) * (uhd + 2);
                for (uint32_t k = 0; k < ATT_HD / 32; k++)
                    if (k < nd) pt[lane + 32 * k] = acc[k];
                if (lane == 0) {
                    pt[uhd] = m;
                    pt[uhd + 1] = s;
                }
            }
        });
    });
    if (e1) return e1;
    // out[t, h] = Σ_j acc_j·e^(m_j − M) / Σ_j s_j·e^(m_j − M) · σ(gate): a work-group per (h, t)
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wj(range<1>(1024), h);
        h.parallel_for(nd_range<2>(range<2>((size_t)n_head * WG, (size_t)n), range<2>(WG, 1)), [=](nd_item<2> it) {
            const size_t hh = it.get_group(0), t = it.get_group(1);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const size_t uhd = (size_t)hd;
            const float* pt = part + (t * n_head + hh) * (size_t)nsplit * (uhd + 2);
            float m = -3.4e38f;
            for (uint32_t j = lane; j < (uint32_t)nsplit; j += (uint32_t)WG)
                if (pt[j * (uhd + 2) + uhd + 1] > 0.f) m = sycl::fmax(m, pt[j * (uhd + 2) + uhd]);
            m = wg_max(it, m);
            float den = 0.f;
            for (uint32_t j = lane; j < (uint32_t)nsplit; j += (uint32_t)WG) {
                const float* pj = pt + j * (uhd + 2);
                const float wt = pj[uhd + 1] > 0.f ? sycl::exp(pj[uhd] - m) : 0.f;
                wj[j] = wt;
                den += pj[uhd + 1] * wt;
            }
            den = wg_sum(it, den);  // a group barrier: every wj is written
            for (uint32_t i = lane; i < (uint32_t)hd; i += (uint32_t)WG) {
                float a = 0.f;
                for (uint32_t j = 0; j < (uint32_t)nsplit; j++) a += pt[j * (uhd + 2) + i] * wj[j];
                const size_t oi = (t * n_head + hh) * uhd + i;
                o[oi] = a / den * sigm(gate[oi]);
            }
        });
    });
}

int rsycl_moe_route(rsycl_ctx* c, const float* logits, uint32_t* ids, float* wts, int n_expert, int n_used, int n) {
    if (n <= 0 || n_expert > 1024) return n <= 0 ? 0 : 2;
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> prob(range<1>(1024), h);
        sycl::local_accessor<float, 1> sv(range<1>(WG), h);
        sycl::local_accessor<uint32_t, 1> si(range<1>(WG), h);
        h.parallel_for(nd_range<1>(range<1>((size_t)n * WG), range<1>(WG)), [=](nd_item<1> it) {
            auto grp = it.get_group();
            const size_t t = it.get_group(0);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const size_t base = t * (size_t)n_expert;
            float m = -3.4e38f;
            for (uint32_t i = lane; i < (uint32_t)n_expert; i += (uint32_t)WG) m = sycl::fmax(m, logits[base + i]);
            sv[lane] = m;
            sycl::group_barrier(grp);
            for (uint32_t s = 128; s > 0; s >>= 1) {
                if (lane < s) sv[lane] = sycl::fmax(sv[lane], sv[lane + s]);
                sycl::group_barrier(grp);
            }
            m = sv[0];
            sycl::group_barrier(grp);
            float sum = 0.f;
            for (uint32_t i = lane; i < (uint32_t)n_expert; i += (uint32_t)WG) {
                const float e = sycl::exp(logits[base + i] - m);
                prob[i] = e;
                sum += e;
            }
            sv[lane] = sum;
            sycl::group_barrier(grp);
            for (uint32_t s = 128; s > 0; s >>= 1) {
                if (lane < s) sv[lane] += sv[lane + s];
                sycl::group_barrier(grp);
            }
            const float inv = 1.f / sv[0];
            sycl::group_barrier(grp);
            for (uint32_t i = lane; i < (uint32_t)n_expert; i += (uint32_t)WG) prob[i] *= inv;
            sycl::group_barrier(grp);
            float total = 0.f;
            for (int k = 0; k < n_used; k++) {
                float bv = -2.f;
                uint32_t bi = 0xFFFFFFFFu;
                for (uint32_t i = lane; i < (uint32_t)n_expert; i += (uint32_t)WG) {
                    if (prob[i] > bv) { bv = prob[i]; bi = i; }
                }
                sv[lane] = bv;
                si[lane] = bi;
                sycl::group_barrier(grp);
                for (uint32_t s = 128; s > 0; s >>= 1) {
                    if (lane < s) {
                        const float ov = sv[lane + s];
                        const uint32_t oi = si[lane + s];
                        if (ov > sv[lane] || (ov == sv[lane] && oi < si[lane])) { sv[lane] = ov; si[lane] = oi; }
                    }
                    sycl::group_barrier(grp);
                }
                if (lane == 0) {
                    ids[t * n_used + k] = si[0];
                    wts[t * n_used + k] = sv[0];
                    prob[si[0]] = -1.f;
                }
                total += sv[0];
                sycl::group_barrier(grp);
            }
            if (lane < (uint32_t)n_used) wts[t * n_used + lane] /= sycl::fmax(total, 1.f / 16384.f);
        });
    });
}

int rsycl_matvec_ids(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* ids, int rows,
                     int cols, int slots, int xdiv, const uint32_t* tables) {
    if (type < 0 || type >= rd::N_TYPES || cols % rd::block_vals(type) != 0) return 2;
    if (slots <= 0) return 0;
    const int rc = rsycl_mmvq_ids(c, type, w, x, y, ids, rows, cols, slots, xdiv, tables);
    if (rc >= 0) return rc;
    const int nb = cols / rd::block_vals(type);
    const size_t row_bytes = (size_t)nb * rd::block_bytes(type);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<2>(range<2>((size_t)slots, (size_t)rows * 32), range<2>(1, 32)),
                       [=](nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t s = it.get_group(0), r = it.get_group(1);
            const int lane = (int)it.get_local_id(1);
            const size_t e = ids[s];
            float acc = rd::lane_sum_t(type, wb + (e * rows + r) * row_bytes, tables, x + (s / xdiv) * (size_t)cols, nb,
                                       lane, 32);
            acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
            if (lane == 0) y[s * rows + r] = acc;
        });
    });
}

int rsycl_moe_combine(rsycl_ctx* c, const float* o, const float* wts, const float* sh, const float* gl, float* y,
                      int n_embd, int n_used, int has_shared, int n) {
    const size_t total = (size_t)n * n_embd;
    return items(c, total, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const size_t t = i / n_embd, cc = i % n_embd;
        float acc = 0.f;
        for (int k = 0; k < n_used; k++) {
            const float v = o[(t * n_used + k) * n_embd + cc] * wts[t * n_used + k];
            acc = k == 0 ? v : acc + v;
        }
        if (has_shared) acc += sh[i] * (1.f / (1.f + sycl::exp(-gl[t])));
        y[i] = acc;
    });
}

int rsycl_eg_gate(rsycl_ctx* c, const float* key, const float* res, const float* wk, const float* wq, float* gate,
                  int ne, int count, float eps, int n) {
    return wg1(c, (size_t)count * n, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const size_t s = g % count, t = g / count;
        const int lane = (int)it.get_local_id(0);
        const size_t base = (t * count + s) * (size_t)ne, wb = s * (size_t)ne;
        float s1 = 0.f, s2 = 0.f;
        for (int k = lane; k < ne; k += (int)WG) {
            s1 += key[base + k] * key[base + k];
            s2 += res[base + k] * res[base + k];
        }
        s1 = wg_sum(it, s1);
        s2 = wg_sum(it, s2);
        const float sc1 = 1.f / sycl::sqrt(s1 / (float)ne + eps), sc2 = 1.f / sycl::sqrt(s2 / (float)ne + eps);
        float d = 0.f;
        for (int k = lane; k < ne; k += (int)WG) d += (key[base + k] * sc1 * wk[wb + k]) * (res[base + k] * sc2 * wq[wb + k]);
        d = wg_sum(it, d);
        if (lane == 0) {
            const float xv = d * (1.f / sycl::sqrt((float)ne));
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(xv), 1e-6f));
            const float sgn = xv > 0.f ? 1.f : (xv < 0.f ? -1.f : 0.f);
            gate[t * count + s] = 1.f / (1.f + sycl::exp(-sgn * mag));
        }
    });
}

int rsycl_eg_mul(rsycl_ctx* c, const float* value, const float* gate, float* o, int n, int ne, int count) {
    const size_t width = (size_t)ne * count, total = (size_t)n * width;
    return items(c, total, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const size_t t = i / width, s = (i % width) / ne, cc = i % ne;
        o[i] = value[t * ne + cc] * gate[t * count + s];
    });
}

int rsycl_eg_conv(rsycl_ctx* c, const float* x, const float* gated, const float* w, float* hist, float* res, int n,
                  int width, int k, int h, int dil, float* snap) {
    return items(c, (size_t)width, [=](nd_item<1> it) {
        const size_t cc = it.get_global_id(0);
        if (cc >= (size_t)width) return;
        float hc[32], wt[8];
        for (int i = 0; i < h; i++) hc[i] = hist[cc * h + i];
        for (int j = 0; j < k; j++) wt[j] = w[cc * k + j];
        for (int t = 0; t < n; t++) {
            const float xv = x[(size_t)t * width + cc];
            float acc = 0.f;
            for (int j = 0; j < k; j++) {
                const int back = (k - 1 - j) * dil;
                acc += wt[j] * (back == 0 ? xv : hc[h - back]);
            }
            const float cv = acc / (1.f + sycl::exp(-acc));
            res[(size_t)t * width + cc] += gated[(size_t)t * width + cc] + cv;
            if (h > 0) {
                for (int i = 0; i + 1 < h; i++) hc[i] = hc[i + 1];
                hc[h - 1] = xv;
            }
            if (snap)
                for (int i = 0; i < h; i++) snap[((size_t)t * width + cc) * h + i] = hc[i];
        }
        for (int i = 0; i < h; i++) hist[cc * h + i] = hc[i];
    });
}

// `a` before `b`: the larger value, then the lower column.
inline bool tk_before(float av, uint32_t ai, float bv, uint32_t bi) { return av > bv || (av == bv && ai < bi); }

int rsycl_topk_parts(rsycl_ctx* c, const float* x, float* vals, uint32_t* ids, int cols, int rows, int chunk, int k) {
    if (k <= 0 || k > 32 || chunk <= 0) return 2;
    const int groups = (cols + chunk - 1) / chunk;
    const size_t total = (size_t)rows * groups;
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lv(range<1>(WG * 32), h);
        sycl::local_accessor<uint32_t, 1> li(range<1>(WG * 32), h);
        h.parallel_for(nd_range<1>(range<1>(total * WG), range<1>(WG)), [=](nd_item<1> it) {
            const size_t g = it.get_group(0);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const size_t r = g / (size_t)groups;
            const int c0 = (int)(g % (size_t)groups) * chunk;
            const int c1 = sycl::min(c0 + chunk, cols);
            const float* row = x + r * (size_t)cols;
            float tv[32];
            uint32_t ti[32];
            int n = 0;
            // this lane's columns in ascending order: an equal value never moves ahead of an earlier one
            for (int i = c0 + (int)lane; i < c1; i += (int)WG) {
                const float v = row[i];
                if (n == k && v <= tv[k - 1]) continue;
                int at = n < k ? n : k - 1;
                while (at > 0 && tv[at - 1] < v) {
                    tv[at] = tv[at - 1];
                    ti[at] = ti[at - 1];
                    --at;
                }
                tv[at] = v;
                ti[at] = (uint32_t)i;
                if (n < k) ++n;
            }
            const size_t o = (size_t)lane * k;
            for (int j = 0; j < k; ++j) {
                lv[o + j] = j < n ? tv[j] : -3.4e38f;
                li[o + j] = j < n ? ti[j] : 0xffffffffu;
            }
            sycl::group_barrier(it.get_group());
            // tree of merges: list `lane` takes the best k of itself and list `lane + s`
            for (uint32_t s = 1; s < (uint32_t)WG; s <<= 1) {
                if (lane % (2 * s) == 0) {
                    const size_t a = (size_t)lane * k, b = (size_t)(lane + s) * k;
                    int ia = 0, ib = 0;
                    for (int j = 0; j < k; ++j) {
                        const bool takea = tk_before(lv[a + ia], li[a + ia], lv[b + ib], li[b + ib]);
                        tv[j] = takea ? lv[a + ia] : lv[b + ib];
                        ti[j] = takea ? li[a + ia] : li[b + ib];
                        if (takea) ++ia; else ++ib;
                    }
                    for (int j = 0; j < k; ++j) {
                        lv[a + j] = tv[j];
                        li[a + j] = ti[j];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            if (lane < (uint32_t)k) {
                vals[g * k + lane] = lv[lane];
                ids[g * k + lane] = li[lane];
            }
        });
    });
}

// `a` before `b` for argmax: valid index before sentinel, larger value first, then lower column.
inline bool argmax_before(float av, uint32_t ai, float bv, uint32_t bi) {
    if (ai == 0xffffffffu) return false;
    if (bi == 0xffffffffu) return true;
    return av > bv || (av == bv && ai < bi);
}

int rsycl_argmax_rows(rsycl_ctx* c, const float* x, float* part_vals, uint32_t* part_ids, uint32_t* out_pairs,
                      int cols, int rows, int chunk) {
    if (cols <= 0 || rows <= 0 || chunk <= 0) return 2;
    const int groups = (cols + chunk - 1) / chunk;
    const size_t total = (size_t)rows * (size_t)groups;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // Stage 1: per-(row, chunk) argmax using only 2 KB SLM (vs 64 KB in topk_parts).
    // When a row fits in one chunk (`groups == 1`), write directly to `out_pairs` in one launch.
    const int rc = run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lv(range<1>(WG), h);
        sycl::local_accessor<uint32_t, 1> li(range<1>(WG), h);
        h.parallel_for(nd_range<1>(range<1>(total * WG), range<1>(WG)), [=](nd_item<1> it) {
            const size_t g = it.get_group(0);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const size_t r = g / (size_t)groups;
            const int c0 = (int)(g % (size_t)groups) * chunk;
            const int c1 = sycl::min(c0 + chunk, cols);
            const float* row = x + r * (size_t)cols;
            float bv = neg_inf;
            uint32_t bi = 0xffffffffu;
            for (int i = c0 + (int)lane; i < c1; i += (int)WG) {
                const float v = row[i];
                if (bi == 0xffffffffu || v > bv) {
                    bv = v;
                    bi = (uint32_t)i;
                }
            }
            lv[lane] = bv;
            li[lane] = bi;
            sycl::group_barrier(it.get_group());
            for (uint32_t s = WG / 2; s > 0; s >>= 1) {
                if (lane < s && argmax_before(lv[lane + s], li[lane + s], lv[lane], li[lane])) {
                    lv[lane] = lv[lane + s];
                    li[lane] = li[lane + s];
                }
                sycl::group_barrier(it.get_group());
            }
            if (lane == 0) {
                if (groups == 1) {
                    out_pairs[2 * r] = li[0];
                    out_pairs[2 * r + 1] = sycl::bit_cast<uint32_t>(lv[0]);
                } else {
                    part_vals[g] = lv[0];
                    part_ids[g] = li[0];
                }
            }
        });
    });
    if (rc != 0 || groups == 1) return rc;
    // Stage 2 (PickMerge): 1 work-group per row merges all chunk partials on device.
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lv(range<1>(WG), h);
        sycl::local_accessor<uint32_t, 1> li(range<1>(WG), h);
        h.parallel_for(nd_range<1>(range<1>((size_t)rows * WG), range<1>(WG)), [=](nd_item<1> it) {
            const size_t r = it.get_group(0);
            const uint32_t lane = (uint32_t)it.get_local_id(0);
            const size_t base = r * (size_t)groups;
            float bv = neg_inf;
            uint32_t bi = 0xffffffffu;
            for (int p = (int)lane; p < groups; p += (int)WG) {
                const float v = part_vals[base + p];
                const uint32_t id = part_ids[base + p];
                if (argmax_before(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            lv[lane] = bv;
            li[lane] = bi;
            sycl::group_barrier(it.get_group());
            for (uint32_t s = WG / 2; s > 0; s >>= 1) {
                if (lane < s && argmax_before(lv[lane + s], li[lane + s], lv[lane], li[lane])) {
                    lv[lane] = lv[lane + s];
                    li[lane] = li[lane + s];
                }
                sycl::group_barrier(it.get_group());
            }
            if (lane == 0) {
                out_pairs[2 * r] = li[0];
                out_pairs[2 * r + 1] = sycl::bit_cast<uint32_t>(lv[0]);
            }
        });
    });
}

#endif

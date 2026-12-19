// Vision transformer kernels for SYCL (plan V1, docs/piano-vision-sycl.md): the same arithmetic as the
// CUDA kernels of crates/rustico-cuda/kernels/vision.cu and the CPU reference of rustico-vision, in f32.
// Without oneAPI (RSYCL_STUB) every function returns 3: the encoder has no host stub (use the CPU one).
#include "rsycl.h"

#ifdef RSYCL_STUB

int rsycl_vit_convert(rsycl_ctx*, const void*, int, float*, size_t, int) { return 3; }
int rsycl_vit_linear(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, int) { return 3; }
int rsycl_vit_layernorm(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, float) { return 3; }
int rsycl_vit_gelu(rsycl_ctx*, float*, size_t) { return 3; }
int rsycl_vit_add(rsycl_ctx*, float*, const float*, size_t) { return 3; }
int rsycl_vit_rope(rsycl_ctx*, float*, const float*, int, int, int) { return 3; }
int rsycl_vit_attention(rsycl_ctx*, const float*, float*, int, int, int, float) { return 3; }

#else

#include "ctx.h"

using sycl::nd_item;
using sycl::nd_range;
using sycl::range;

namespace {

constexpr size_t WG = 256;
constexpr int T = 16;  // tile of the linear kernel: T x T outputs, T values of k per step

inline size_t up(size_t n, size_t m) { return (n + m - 1) / m * m; }

template <class F>
int run(rsycl_ctx* c, F&& f) {
    try {
        rsycl_rec(c, c->q.submit(f));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <class F>
int items(rsycl_ctx* c, size_t n, F kernel) {
    if (n == 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(up(n, WG)), range<1>(WG)), kernel);
    });
}

}  // namespace

// dst[i] (+)= float(src[i]); ty: 0 = f32, 1 = f16, 2 = bf16 (little endian, as in GGUF).
int rsycl_vit_convert(rsycl_ctx* c, const void* src, int ty, float* dst, size_t n, int add) {
    const uint8_t* s = static_cast<const uint8_t*>(src);
    return items(c, n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        float v;
        if (ty == 0) {
            v = reinterpret_cast<const float*>(s)[i];
        } else if (ty == 1) {
            v = static_cast<float>(reinterpret_cast<const sycl::half*>(s)[i]);
        } else {
            const uint32_t bits = (uint32_t)reinterpret_cast<const uint16_t*>(s)[i] << 16;
            v = sycl::bit_cast<float>(bits);
        }
        dst[i] = add ? dst[i] + v : v;
    });
}

// y[t][r] = sum_k x[t][k] * w[r][k] + b[r]   (x: n x k, w: m x k, y: n x m), f32.
// A work-group of 16 x 16 threads computes 64 x 64 outputs, 4 x 4 per thread, with 16 values of k per step.
int rsycl_vit_linear(rsycl_ctx* c, const float* x, const float* w, const float* b, float* y, int n, int k, int m) {
    if (n == 0 || m == 0) return 0;
    const size_t gt = up(n, 64) / 4, gr = up(m, 64) / 4;
    return run(c, [&](sycl::handler& h) {
        sycl::local_accessor<float, 2> xs(range<2>(64, T + 1), h);
        sycl::local_accessor<float, 2> ws(range<2>(64, T + 1), h);
        h.parallel_for(nd_range<2>(range<2>(gt, gr), range<2>(16, 16)), [=](nd_item<2> it) {
            const int lt = (int)it.get_local_id(0), lr = (int)it.get_local_id(1);
            const int lin = lt * 16 + lr;
            const long bt = (long)it.get_group(0) * 64, br = (long)it.get_group(1) * 64;
            float acc[4][4] = {};
            for (int k0 = 0; k0 < k; k0 += T) {
                for (int q = 0; q < 4; q++) {
                    const int idx = lin + q * 256, row = idx / T, kk = idx % T;
                    const long tt = bt + row, rr = br + row;
                    xs[row][kk] = (tt < n && k0 + kk < k) ? x[(size_t)tt * k + k0 + kk] : 0.f;
                    ws[row][kk] = (rr < m && k0 + kk < k) ? w[(size_t)rr * k + k0 + kk] : 0.f;
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int kk = 0; kk < T; kk++) {
                    float a[4], bb[4];
                    for (int i = 0; i < 4; i++) a[i] = xs[lt * 4 + i][kk];
                    for (int j = 0; j < 4; j++) bb[j] = ws[lr * 4 + j][kk];
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) acc[i][j] += a[i] * bb[j];
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            for (int i = 0; i < 4; i++) {
                const long tt = bt + lt * 4 + i;
                if (tt >= n) continue;
                for (int j = 0; j < 4; j++) {
                    const long rr = br + lr * 4 + j;
                    if (rr < m) y[(size_t)tt * m + rr] = acc[i][j] + (b ? b[rr] : 0.f);
                }
            }
        });
    });
}

// LayerNorm of each row (one work-group per row): out = (x - mean) / sqrt(var + eps) * w + b.
int rsycl_vit_layernorm(rsycl_ctx* c, const float* x, const float* w, const float* b, float* out, int rows, int e,
                        float eps) {
    if (rows == 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>((size_t)rows * WG), range<1>(WG)), [=](nd_item<1> it) {
            const size_t row = it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            const float* xr = x + row * e;
            float* o = out + row * e;
            float s = 0.f;
            for (int i = lid; i < e; i += (int)WG) s += xr[i];
            const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / e;
            float q = 0.f;
            for (int i = lid; i < e; i += (int)WG) {
                const float d = xr[i] - mean;
                q += d * d;
            }
            const float inv = 1.f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), q, sycl::plus<float>()) / e + eps);
            for (int i = lid; i < e; i += (int)WG) o[i] = (xr[i] - mean) * inv * w[i] + b[i];
        });
    });
}

// GELU of ggml's tanh form, saturated like the CPU reference.
int rsycl_vit_gelu(rsycl_ctx* c, float* x, size_t n) {
    return items(c, n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float v = x[i];
        if (v <= -10.f) {
            x[i] = 0.f;
        } else if (v < 10.f) {
            x[i] = 0.5f * v * (1.f + sycl::tanh(0.7978845608f * v * (1.f + 0.044715f * v * v)));
        }
    });
}

int rsycl_vit_add(rsycl_ctx* c, float* y, const float* x, size_t n) {
    return items(c, n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) y[i] += x[i];
    });
}

// Rotates the pairs (i, i + half) of the q and k heads of qkv rows [q | k | v]; rope holds (cos, sin)
// per token and pair.
int rsycl_vit_rope(rsycl_ctx* c, float* qkv, const float* rope, int n, int heads, int hd) {
    const int half_ = hd / 2;
    const size_t total = (size_t)n * 2 * heads * half_;
    return items(c, total, [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int i = (int)(idx % half_);
        const size_t r = idx / half_;
        const int hh = (int)(r % heads);
        const int part = (int)((r / heads) % 2);
        const size_t t = r / heads / 2;
        float* v = qkv + t * 3 * heads * hd + (size_t)part * heads * hd + (size_t)hh * hd;
        const float cs = rope[(t * half_ + i) * 2], sn = rope[(t * half_ + i) * 2 + 1];
        const float a = v[i], d = v[i + half_];
        v[i] = a * cs - d * sn;
        v[i + half_] = a * sn + d * cs;
    });
}

// Full attention in the flash form: a work-group of 256 threads takes 32 queries of one head and walks the
// keys in tiles of 32 with an online softmax, so every K/V tile is read from memory once per 32 queries
// instead of once per query. hd <= 256 (the caller checks). Thread t owns row t / 8 of the tile and the
// output columns (t % 8) + 8 i.
int rsycl_vit_attention(rsycl_ctx* c, const float* qkv, float* out, int n, int heads, int hd, float scale) {
    constexpr int BQ = 32, BK = 32, MAXO = 32;
    if (n == 0) return 0;
    const size_t qtiles = ((size_t)n + BQ - 1) / BQ;
    return run(c, [&](sycl::handler& h) {
        const int hs = hd + 1;
        sycl::local_accessor<float, 1> qs((size_t)BQ * hs, h);
        sycl::local_accessor<float, 1> ks((size_t)BK * hs, h);
        sycl::local_accessor<float, 1> vs((size_t)BK * hd, h);
        sycl::local_accessor<float, 1> ss((size_t)BQ * (BK + 1), h);
        sycl::local_accessor<float, 1> pm((size_t)BQ * 8, h);
        sycl::local_accessor<float, 1> ps((size_t)BQ * 8, h);
        sycl::local_accessor<float, 1> ms(BQ, h);
        sycl::local_accessor<float, 1> ls(BQ, h);
        h.parallel_for(nd_range<2>(range<2>(qtiles, (size_t)heads * WG), range<2>(1, WG)), [=](nd_item<2> it) {
            const int lid = (int)it.get_local_id(1);
            const int hh = (int)it.get_group(1);
            const int e = heads * hd;
            const size_t stride = 3ull * e;
            const int q0 = (int)it.get_group(0) * BQ;
            const int row = lid / 8, sub = lid % 8;
            auto bar = [&] { it.barrier(sycl::access::fence_space::local_space); };
            for (int i = lid; i < BQ * hd; i += (int)WG) {
                const int r = i / hd, d = i % hd;
                qs[r * hs + d] = (q0 + r < n) ? qkv[(size_t)(q0 + r) * stride + (size_t)hh * hd + d] : 0.f;
            }
            if (lid < BQ) {
                ms[lid] = -3.0e38f;
                ls[lid] = 0.f;
            }
            float o[MAXO];
            for (int i = 0; i < MAXO; i++) o[i] = 0.f;
            for (int k0 = 0; k0 < n; k0 += BK) {
                for (int i = lid; i < BK * hd; i += (int)WG) {
                    const int r = i / hd, d = i % hd;
                    const bool ok = k0 + r < n;
                    const size_t base = (size_t)(k0 + r) * stride + (size_t)hh * hd + d;
                    ks[r * hs + d] = ok ? qkv[base + e] : 0.f;
                    vs[r * hd + d] = ok ? qkv[base + 2 * (size_t)e] : 0.f;
                }
                bar();
                for (int u = 0; u < (BQ * BK) / (int)WG; u++) {
                    const int idx = lid + u * (int)WG, r = idx / BK, cidx = idx % BK;
                    float acc = 0.f;
                    for (int d = 0; d < hd; d++) acc = sycl::fma(qs[r * hs + d], ks[cidx * hs + d], acc);
                    ss[r * (BK + 1) + cidx] = (k0 + cidx < n) ? acc * scale : -3.0e38f;
                }
                bar();
                float mx = -3.0e38f;
                for (int j = 0; j < BK / 8; j++) mx = sycl::fmax(mx, ss[row * (BK + 1) + sub * (BK / 8) + j]);
                pm[row * 8 + sub] = mx;
                bar();
                float tmax = pm[row * 8];
                for (int j = 1; j < 8; j++) tmax = sycl::fmax(tmax, pm[row * 8 + j]);
                const float m_old = ms[row], m_new = sycl::fmax(m_old, tmax);
                const float alpha = sycl::exp(m_old - m_new);
                float psum = 0.f;
                for (int j = 0; j < BK / 8; j++) {
                    float& sv = ss[row * (BK + 1) + sub * (BK / 8) + j];
                    sv = sycl::exp(sv - m_new);
                    psum += sv;
                }
                ps[row * 8 + sub] = psum;
                bar();
                if (sub == 0) {
                    float tot = 0.f;
                    for (int j = 0; j < 8; j++) tot += ps[row * 8 + j];
                    ls[row] = ls[row] * alpha + tot;
                    ms[row] = m_new;
                }
                for (int i = 0; i * 8 + sub < hd; i++) {
                    const int d = i * 8 + sub;
                    float acc = o[i] * alpha;
                    for (int j = 0; j < BK; j++) acc = sycl::fma(ss[row * (BK + 1) + j], vs[j * hd + d], acc);
                    o[i] = acc;
                }
                bar();
            }
            if (q0 + row < n) {
                const float inv = 1.f / ls[row];
                for (int i = 0; i * 8 + sub < hd; i++)
                    out[(size_t)(q0 + row) * e + (size_t)hh * hd + i * 8 + sub] = o[i] * inv;
            }
        });
    });
}

#endif

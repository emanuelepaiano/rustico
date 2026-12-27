// The small elementwise steps of NemoChonk's forward on the device, one token: the residual
// streams, the squared ReLU, the indexer's LayerNorm and a sum. All f32, same arithmetic as
// rustico-cpu `reference::nemochonk`. No host stub: with RSYCL_STUB the functions return 3.
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_nc_stream_read(rsycl_ctx*, const float*, const float*, float*, int, int) { return 3; }
int rsycl_nc_stream_read_rms_norm(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, int, float) {
    return 3;
}
int rsycl_nc_stream_write(rsycl_ctx*, float*, const float*, const float*, const float*, int, int) { return 3; }
int rsycl_nc_stream_init(rsycl_ctx*, const float*, float*, int, int) { return 3; }
int rsycl_nc_relu_sqr(rsycl_ctx*, float*, int, float) { return 3; }
int rsycl_nc_layer_norm(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, float) { return 3; }
int rsycl_nc_add(rsycl_ctx*, const float*, const float*, float*, int) { return 3; }
int rsycl_nc_add_stream_write(rsycl_ctx*, float*, const float*, const float*, const float*, const float*, int, int) {
    return 3;
}
int rsycl_nc_combine_experts(rsycl_ctx*, const float*, const uint32_t*, const float*, float*, int, int) { return 3; }
#else

#include "ctx.h"

namespace {
constexpr int MAX_STREAMS = 8, SG = 16, WG = 8 * SG;

template <class F>
int run(rsycl_ctx* c, size_t n, F f) {
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { f((size_t)i[0]); }));
    } catch (...) {
        return 1;
    }
    return 0;
}
}  // namespace

// every stream starts from the embedding
int rsycl_nc_stream_init(rsycl_ctx* c, const float* x, float* streams, int n, int ns) {
    return run(c, (size_t)n * ns, [=](size_t i) { streams[i] = x[i / ns]; });
}

// x[i] = sum_s streams[i * ns + s] * w[s]
int rsycl_nc_stream_read(rsycl_ctx* c, const float* streams, const float* w, float* x, int n, int ns) {
    return run(c, (size_t)n, [=](size_t i) {
        float sum = 0.0f;
        for (int s = 0; s < ns; s++) sum += streams[i * ns + s] * w[s];
        x[i] = sum;
    });
}

// Fused stream_read + RMSNorm: y[tok, i] = (sum_s streams[(tok * n + i) * ns + s] * w[s]) * scale * norm[i]
int rsycl_nc_stream_read_rms_norm(rsycl_ctx* c, const float* streams, const float* w, const float* norm, float* y,
                                  int tokens, int n, int ns, float eps) {
    if (ns > MAX_STREAMS) return 2;
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)tokens * WG, WG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto group = it.get_group();
            const int lane = (int)it.get_local_id(0);
            const size_t base = (size_t)it.get_group(0) * n;
            float rw[MAX_STREAMS];
            for (int s = 0; s < ns; s++) rw[s] = w[s];
            float sq = 0.0f;
            for (int i = lane; i < n; i += WG) {
                const float* st = streams + (base + i) * ns;
                float sum = 0.0f;
                for (int s = 0; s < ns; s++) sum += st[s] * rw[s];
                y[base + i] = sum;
                sq += sum * sum;
            }
            const float mean = sycl::reduce_over_group(group, sq, sycl::plus<float>()) / (float)n;
            const float scale = sycl::rsqrt(mean + eps);
            for (int i = lane; i < n; i += WG) y[base + i] = y[base + i] * scale * norm[i];
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}

// streams[i] = mix . streams[i] + write * u[i]
int rsycl_nc_stream_write(rsycl_ctx* c, float* streams, const float* mix, const float* write, const float* u, int n,
                          int ns) {
    if (ns > MAX_STREAMS) return 2;
    return run(c, (size_t)n, [=](size_t i) {
        float old[MAX_STREAMS];
        for (int s = 0; s < ns; s++) old[s] = streams[i * ns + s];
        for (int s = 0; s < ns; s++) {
            float v = 0.0f;
            for (int t = 0; t < ns; t++) v += mix[s * ns + t] * old[t];
            streams[i * ns + s] = v + write[s] * u[i];
        }
    });
}

// max(0, v soft-clamped at limit) squared
int rsycl_nc_relu_sqr(rsycl_ctx* c, float* x, int n, float limit) {
    return run(c, (size_t)n, [=](size_t i) {
        const float v = x[i];
        const float t = limit > 0.0f ? limit * sycl::tanh(v / limit) : v;
        const float p = sycl::fmax(t, 0.0f);
        x[i] = p * p;
    });
}

// (x - mean) / sqrt(var + eps) * w + b, row by row
int rsycl_nc_layer_norm(rsycl_ctx* c, const float* x, const float* w, const float* b, float* y, int n, int rows,
                        float eps) {
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)rows * WG, WG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto group = it.get_group();
            const int lane = (int)it.get_local_id(0);
            const float* xr = x + it.get_group(0) * n;
            float* yr = y + it.get_group(0) * n;
            float sum = 0.0f;
            for (int i = lane; i < n; i += WG) sum += xr[i];
            const float mean = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / (float)n;
            float sq = 0.0f;
            for (int i = lane; i < n; i += WG) sq += (xr[i] - mean) * (xr[i] - mean);
            const float var = sycl::reduce_over_group(group, sq, sycl::plus<float>()) / (float)n;
            const float scale = sycl::rsqrt(var + eps);
            for (int i = lane; i < n; i += WG) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}

int rsycl_nc_add(rsycl_ctx* c, const float* a, const float* b, float* y, int n) {
    return run(c, (size_t)n, [=](size_t i) { y[i] = a[i] + b[i]; });
}

// Fused add + stream_write: streams[i] = mix . streams[i] + write * (a[i] + b[i])
int rsycl_nc_add_stream_write(rsycl_ctx* c, float* streams, const float* mix, const float* write, const float* a,
                              const float* b, int n, int ns) {
    if (ns > MAX_STREAMS) return 2;
    return run(c, (size_t)n, [=](size_t i) {
        const float u = a[i] + b[i];
        float old[MAX_STREAMS];
        for (int s = 0; s < ns; s++) old[s] = streams[i * ns + s];
        for (int s = 0; s < ns; s++) {
            float v = 0.0f;
            for (int t = 0; t < ns; t++) v += mix[s * ns + t] * old[t];
            streams[i * ns + s] = v + write[s] * u;
        }
    });
}

// latent[tok * dim + col] += sum_{p in starts[tok]..starts[tok+1]} weights[p] * experts_out[p * dim + col]
int rsycl_nc_combine_experts(rsycl_ctx* c, const float* experts_out, const uint32_t* starts, const float* weights,
                             float* latent, int tokens, int dim) {
    return run(c, (size_t)tokens * dim, [=](size_t idx) {
        const int tok = (int)(idx / dim);
        const int col = (int)(idx % dim);
        const uint32_t from = starts[tok];
        const uint32_t to = starts[tok + 1];
        float s = latent[idx];
        for (uint32_t p = from; p < to; p++) {
            s += weights[p] * experts_out[(size_t)p * dim + col];
        }
        latent[idx] = s;
    });
}
#endif

// NemoChonk's GDP layer on the device, between the input projections and the output one: causal
// convolution and SiLU, L2 norm of q and k, the recurrent state, output gate and group RMSNorm.
// Same steps as rustico-cpu `reference::nemochonk::gdp_token`, for `tokens` tokens in a row.
// Every row of a group's state evolves on its own, so a sub-group owns one row and walks the
// tokens in order. No host stub: with RSYCL_STUB the function returns 3.
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_gdp(rsycl_ctx*, const rsycl_gdp_dims*, const rsycl_gdp_buffers*, int) { return 3; }
#else

#include "ctx.h"

namespace {

constexpr int SG = 16;
constexpr float QK_EPS = 1e-6f;

inline float silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : sycl::log1p(sycl::exp(x)); }

}  // namespace

int rsycl_gdp(rsycl_ctx* c, const rsycl_gdp_dims* dims, const rsycl_gdp_buffers* buf, int tokens) {
    const int groups = dims->groups, n = dims->state, v = dims->value, steps = dims->steps, kernel = dims->kernel;
    if (n % SG != 0 || v % SG != 0 || n / SG > 8 || v > n || tokens < 1 || kernel < 2 || kernel > 8) return 2;
    const rsycl_gdp_buffers b = *buf;
    const float decay_min = dims->decay_min, eps = dims->rms_eps;
    const int nq = groups * n, nk = groups * steps * n, nv = groups * steps * v, channels = nq + nk + nv;
    // scratch: mixed (tokens x channels), then the gated output (tokens x groups x v)
    float* mixed = b.scratch;
    float* raw = mixed + (size_t)tokens * channels;
    // the input of channel `ch` at token `t`
    const auto input = [=](int t, int ch) {
        if (ch < nq) return b.q[(size_t)t * nq + ch];
        if (ch < nq + nk) return b.k[(size_t)t * nk + (ch - nq)];
        return b.v[(size_t)t * nv + (ch - nq - nk)];
    };
    try {
        // causal convolution over the tokens, then SiLU
        rsycl_rec(c, c->q.parallel_for(sycl::range<2>(tokens, channels), [=](sycl::item<2> it) {
            const int t = (int)it[0], ch = (int)it[1], k1 = kernel - 1;
            float sum = 0.0f;
            for (int i = 0; i < kernel; i++) {
                const int at = t - k1 + i;
                const float x = at >= 0 ? input(at, ch) : b.conv_state[(size_t)ch * k1 + i + t];
                sum += x * b.conv[(size_t)ch * kernel + i];
            }
            mixed[(size_t)t * channels + ch] = silu(sum);
        }));
        // the history the next call starts from (read before written: `at` never moves back)
        rsycl_rec(c, c->q.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> id) {
            const int ch = (int)id[0], k1 = kernel - 1;
            float next[8];
            for (int i = 0; i < k1; i++) {
                const int at = tokens - k1 + i;
                next[i] = at >= 0 ? input(at, ch) : b.conv_state[(size_t)ch * k1 + i + tokens];
            }
            for (int i = 0; i < k1; i++) b.conv_state[(size_t)ch * k1 + i] = next[i];
        }));
        // L2 norm of every q and k (the k of one step and group)
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)tokens * groups * (1 + steps) * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const int per = groups * (1 + steps), t = g / per, vec = g % per;
            float* x = mixed + (size_t)t * channels + (size_t)vec * n;  // q of the groups, then k by step
            float sum = 0.0f;
            for (int i = lane; i < n; i += SG) sum += x[i] * x[i];
            const float scale = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) + QK_EPS);
            for (int i = lane; i < n; i += SG) x[i] *= scale;
        }));
        // the recurrence: a sub-group per (group, row of the state), over the tokens in order
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)groups * n * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_group();
            const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const int h = g / n, j = g % n, m = n / SG;
            float* state = b.ssm + (size_t)h * n * n + (size_t)j * n;
            float s[8];
            for (int i = 0; i < m; i++) s[i] = state[i * SG + lane];
            const float scale = 1.0f / sycl::sqrt((float)n);
            for (int t = 0; t < tokens; t++) {
                const float* mt = mixed + (size_t)t * channels;
                float g_log = softplus(b.alpha[(size_t)t * groups + h] + b.dt[h]) * b.a[h];
                if (decay_min < 0.0f) g_log = sycl::clamp(g_log, decay_min, 0.0f);
                const float decay = sycl::exp(g_log);
                for (int i = 0; i < m; i++) s[i] *= decay;
                for (int step = 0; step < steps; step++) {
                    const int at = step * groups + h;
                    const float* k = mt + nq + (size_t)at * n;
                    const float beta = 1.0f / (1.0f + sycl::exp(-b.beta[(size_t)t * groups * steps + at]));
                    float kv[8], dot = 0.0f;
                    for (int i = 0; i < m; i++) {
                        kv[i] = k[i * SG + lane];
                        dot += s[i] * kv[i];
                    }
                    // a value narrower than the state: the rest is zero
                    const float value = j < v ? mt[nq + nk + (size_t)at * v + j] : 0.0f;
                    const float delta = (value - sycl::reduce_over_group(sg, dot, sycl::plus<float>())) * beta;
                    for (int i = 0; i < m; i++) s[i] += kv[i] * delta;
                }
                if (j < v) {
                    const float* q = mt + (size_t)h * n;
                    float dot = 0.0f;
                    for (int i = 0; i < m; i++) dot += s[i] * q[i * SG + lane];
                    const float out = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                    if (lane == 0) {
                        const size_t o = (size_t)t * groups * v + (size_t)h * v + j;
                        raw[o] = out * silu(b.gate[o]);
                    }
                }
            }
            for (int i = 0; i < m; i++) state[i * SG + lane] = s[i];
        }));
        // RMSNorm of every group's output
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)tokens * groups * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const float* x = raw + (size_t)g * v;
            float sum = 0.0f;
            for (int i = lane; i < v; i += SG) sum += x[i] * x[i];
            const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float)v;
            const float scale = sycl::rsqrt(mean + eps);
            const float* w = b.norm + (size_t)(g % groups) * v;
            for (int i = lane; i < v; i += SG) b.out[(size_t)g * v + i] = x[i] * scale * w[i];
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}
#endif

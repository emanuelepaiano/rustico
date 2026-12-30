// Dedicated SYCL kernels for Thinking Machines Lab `inkling2` and `inkling2_loop`.
// Keeps the entire 48-slot looped forward pass resident in device VRAM (zero host<->GPU
// round-trips between layers). Does not touch any qwen4exp or nemochonk kernel.
#include "rsycl.h"

#ifdef RSYCL_STUB

#define STUB(...) { return 3; }
int rsycl_ink_depth_mix(rsycl_ctx*, const float*, int, const float*, const float*, float*, int, int, int, int) STUB()
int rsycl_ink_concat_norm(rsycl_ctx*, const float*, const float*, float*, int, int) STUB()
int rsycl_ink_control_apply(rsycl_ctx*, const float*, const float*, const float*, const float*, float*, int) STUB()
int rsycl_ink_shortconv(rsycl_ctx*, const float*, const float*, const float*, float*, float*, int, int, int, int) STUB()
int rsycl_ink_clip_tau(rsycl_ctx*, float*, const float*, float, int, int, float, int, int, int, int) STUB()
int rsycl_ink_kv_store(rsycl_ctx*, const float*, const float*, float*, float*, int, int, int) STUB()
int rsycl_ink_rel_attn(rsycl_ctx*, const float*, const float*, const float*, const float*, const float*, const float*,
                       const float*, float*, int, int, int, int, int, int, int, int) STUB()
int rsycl_ink_sigmoid_topk(rsycl_ctx*, const float*, const float*, uint32_t*, float*, int, int, float, int) STUB()
int rsycl_ink_add(rsycl_ctx*, const float*, float*, int) STUB()
int rsycl_ink_softcap(rsycl_ctx*, float*, float, int) STUB()
int rsycl_ink_steer(rsycl_ctx*, float*, const float*, float, int, int, int) STUB()
int rsycl_nemo_steer_streams(rsycl_ctx*, float*, const float*, float, int, int, int, int) STUB()

#else  // ---- SYCL ----------------------------------------------------------------------------------

#include <limits>
#include "ctx.h"

using sycl::nd_item;
using sycl::nd_range;
using sycl::range;

namespace {

constexpr size_t WG = 256;
constexpr int MAX_BLOCKS = 32;

inline size_t up(size_t n, size_t m) { return (n + m - 1) / m * m; }
inline float sigm(float v) { return 1.f / (1.f + sycl::exp(-v)); }

template <int D>
inline float wg_sum(nd_item<D> it, float v) {
    return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
}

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

template <class F>
int wg1(rsycl_ctx* c, size_t groups, F kernel) {
    if (groups == 0) return 0;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), kernel);
    });
}

}  // namespace

// `blocks_ring` stores `n_blocks` tensors of stride `block_stride` floats (`>= t * e`),
// ordered oldest-first; `mix` visits `[blocks[n_blocks-1], ..., blocks[0], cur]`.
// Output `out` has shape `[n_queries, t, e]` (query-major so each query is a contiguous `[t, e]` slice!).
int rsycl_ink_depth_mix(rsycl_ctx* c, const float* blocks_ring, int n_blocks, const float* cur,
                        const float* query, float* out, int n_queries, int t, int e, int block_stride) {
    const int n_states = n_blocks + 1;
    if (n_states > MAX_BLOCKS) return 2;
    const float inv_sqrt_e = sycl::rsqrt((float)e);
    const size_t groups = (size_t)t * (size_t)n_queries;
    return wg1(c, groups, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const int tok = (int)(g / (size_t)n_queries);
        const int q = (int)(g % (size_t)n_queries);
        const int tid = (int)it.get_local_id(0);
        const float* qv = query + (size_t)q * (size_t)e;

        float inv_rms[MAX_BLOCKS];
        float scores[MAX_BLOCKS];
        float max_s = -std::numeric_limits<float>::infinity();

        for (int s = 0; s < n_states; ++s) {
            const float* src = (s < n_blocks)
                                   ? (blocks_ring + (size_t)(n_blocks - 1 - s) * (size_t)block_stride +
                                      (size_t)tok * (size_t)e)
                                   : (cur + (size_t)tok * (size_t)e);
            float ss = 0.f;
            float dot = 0.f;
            for (int i = tid; i < e; i += (int)WG) {
                const float v = src[i];
                ss += v * v;
                dot += v * qv[i];
            }
            ss = wg_sum(it, ss);
            dot = wg_sum(it, dot);
            const float inv = sycl::rsqrt(ss / (float)e + 1e-6f);
            inv_rms[s] = inv;
            const float sc = dot * inv * inv_sqrt_e;
            scores[s] = sc;
            if (sc > max_s) max_s = sc;
        }

        float sum_exp = 0.f;
        for (int s = 0; s < n_states; ++s) {
            scores[s] = sycl::exp(scores[s] - max_s);
            sum_exp += scores[s];
        }
        const float inv_sum = 1.f / sycl::fmax(sum_exp, 1e-20f);
        for (int s = 0; s < n_states; ++s) {
            scores[s] *= inv_sum * inv_rms[s];
        }

        float* dst = out + ((size_t)q * (size_t)t + (size_t)tok) * (size_t)e;
        for (int i = tid; i < e; i += (int)WG) {
            float acc = 0.f;
            for (int s = 0; s < n_states; ++s) {
                const float* src = (s < n_blocks)
                                       ? (blocks_ring + (size_t)(n_blocks - 1 - s) * (size_t)block_stride +
                                          (size_t)tok * (size_t)e)
                                       : (cur + (size_t)tok * (size_t)e);
                acc += scores[s] * src[i];
            }
            dst[i] = acc;
        }
    });
}

int rsycl_ink_concat_norm(rsycl_ctx* c, const float* cur, const float* msg, float* out, int t, int e) {
    return wg1(c, (size_t)t, [=](nd_item<1> it) {
        const int tok = (int)it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const float* a = cur + (size_t)tok * (size_t)e;
        const float* b = msg + (size_t)tok * (size_t)e;
        float* dst = out + (size_t)tok * (size_t)(2 * e);

        float sa = 0.f, sb = 0.f;
        for (int i = tid; i < e; i += (int)WG) {
            sa += a[i] * a[i];
            sb += b[i] * b[i];
        }
        const float ia = sycl::rsqrt(wg_sum(it, sa) / (float)e + 1e-6f);
        const float ib = sycl::rsqrt(wg_sum(it, sb) / (float)e + 1e-6f);
        for (int i = tid; i < e; i += (int)WG) {
            dst[i] = a[i] * ia;
            dst[e + i] = b[i] * ib;
        }
    });
}

int rsycl_ink_control_apply(rsycl_ctx* c, const float* cur, const float* msg, const float* gain,
                            const float* forget, float* out, int n) {
    return items(c, (size_t)n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < (size_t)n) {
            const float g = sycl::tanh(gain[i]);
            const float f = sycl::tanh(forget[i]);
            out[i] = (1.f - f) * cur[i] + g * msg[i];
        }
    });
}

int rsycl_ink_shortconv(rsycl_ctx* c, const float* cur, const float* weight, const float* dyn_taps,
                        float* state, float* out, int n_ch, int n_heads, int n_conv, int t) {
    const int d_conv = n_conv - 1;
    const int ch_per_head = n_heads > 0 ? (n_ch / n_heads) : n_ch;
    const float inv_norm = sycl::rsqrt((float)((dyn_taps ? 2 : 1) * n_conv + 1));
    return items(c, (size_t)n_ch, [=](nd_item<1> it) {
        const int ch = (int)it.get_global_id(0);
        if (ch >= n_ch) return;
        float* st = state + (size_t)ch * (size_t)d_conv;
        const float* w = weight + (size_t)ch * (size_t)n_conv;
        const int h = ch / ch_per_head;

        for (int tok = 0; tok < t; ++tok) {
            const float x = cur[(size_t)tok * (size_t)n_ch + (size_t)ch];
            float acc = 0.f;
            for (int k = 0; k < d_conv; ++k) {
                acc += st[k] * w[k];
            }
            acc += x * w[d_conv];

            if (dyn_taps) {
                const float* taps = dyn_taps + ((size_t)tok * (size_t)n_heads + (size_t)h) * (size_t)n_conv;
                acc += x * taps[0];
                for (int lag = 1; lag < n_conv; ++lag) {
                    acc += st[d_conv - lag] * taps[lag];
                }
            }

            for (int k = 0; k + 1 < d_conv; ++k) {
                st[k] = st[k + 1];
            }
            if (d_conv > 0) st[d_conv - 1] = x;

            out[(size_t)tok * (size_t)n_ch + (size_t)ch] = (x + acc) * inv_norm;
        }
    });
}

int rsycl_ink_clip_tau(rsycl_ctx* c, float* x, const float* scale, float threshold, int pos0,
                       int log_floor, float log_alpha, int apply_tau, int head_dim, int n_head, int t) {
    const size_t groups = (size_t)t * (size_t)n_head;
    const int row_dim = n_head * head_dim;
    return wg1(c, groups, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const int tok = (int)(g / (size_t)n_head);
        const int h = (int)(g % (size_t)n_head);
        const int tid = (int)it.get_local_id(0);
        float* hd = x + (size_t)tok * (size_t)row_dim + (size_t)h * (size_t)head_dim;
        const float* sc = scale ? (scale + (size_t)h * (size_t)head_dim) : nullptr;

        float ss = 0.f;
        for (int i = tid; i < head_dim; i += (int)WG) {
            float v = hd[i];
            if (sc) {
                v *= sc[i];
                hd[i] = v;
            }
            ss += v * v;
        }
        const float norm = sycl::sqrt(wg_sum(it, ss));
        float mult = (norm > threshold) ? (threshold / norm) : 1.f;
        if (apply_tau) {
            const float p = (float)(pos0 + tok + 1) / (float)log_floor;
            const float tv = 1.f + log_alpha * sycl::log(sycl::fmax(p, 1.f));
            mult *= tv;
        }
        if (mult != 1.f) {
            for (int i = tid; i < head_dim; i += (int)WG) {
                hd[i] *= mult;
            }
        }
    });
}

int rsycl_ink_kv_store(rsycl_ctx* c, const float* k, const float* v, float* k_cache, float* v_cache,
                       int pos0, int kv_dim, int t) {
    const size_t total = (size_t)t * (size_t)kv_dim;
    return items(c, total, [=](nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t dst = (size_t)pos0 * (size_t)kv_dim + idx;
        k_cache[dst] = k[idx];
        v_cache[dst] = v[idx];
    });
}

// Relative-position bias causal attention with per-query sink and output sigmoid gate.
// 1 work-group (WG=256) per (tok, head); online softmax over positions [start..=pos].
int rsycl_ink_rel_attn(rsycl_ctx* c, const float* q, const float* k_cache, const float* v_cache,
                       const float* rel, const float* rel_bias, const float* sinks, const float* gate,
                       float* out, int pos0, int nh, int nkv, int hd, int n_rel, int extent,
                       int swa_win, int t) {
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;
    const int group = nh / (nkv > 0 ? nkv : 1);
    const float scale = sycl::rsqrt((float)hd);
    const size_t groups = (size_t)t * (size_t)nh;
    // Note: hd <= 256 (128 on Inkling-2-Mini), so tid < hd maps 1:1 to output dimension!
    return wg1(c, groups, [=](nd_item<1> it) {
        const size_t g = it.get_group(0);
        const int tok = (int)(g / (size_t)nh);
        const int h = (int)(g % (size_t)nh);
        const int kh = h / group;
        const int tid = (int)it.get_local_id(0);

        const int pos = pos0 + tok;
        const int start = (swa_win > 0 && pos + 1 > swa_win) ? (pos + 1 - swa_win) : 0;

        const float* qh = q + (size_t)tok * (size_t)q_dim + (size_t)h * (size_t)hd;
        const float* rh = rel + ((size_t)tok * (size_t)nh + (size_t)h) * (size_t)n_rel;
        const float qv = (tid < hd) ? qh[tid] : 0.f;
        const float rv = (tid < n_rel) ? rh[tid] : 0.f;

        float max_s = sinks[(size_t)tok * (size_t)nh + (size_t)h];
        float sum_exp = 1.f;  // exp(sink - sink) = 1
        float acc = 0.f;

        for (int p = start; p <= pos; ++p) {
            const float* kp = k_cache + (size_t)p * (size_t)kv_dim + (size_t)kh * (size_t)hd;
            const float* vp = v_cache + (size_t)p * (size_t)kv_dim + (size_t)kh * (size_t)hd;
            const float qk_part = (tid < hd) ? (qv * kp[tid]) : 0.f;
            const int dist = pos - p;
            float rb_part = 0.f;
            if (dist < extent && tid < n_rel) {
                rb_part = rv * rel_bias[(size_t)dist * (size_t)n_rel + (size_t)tid];
            }
            const float sc = wg_sum(it, qk_part * scale + rb_part);
            if (sc > max_s) {
                const float corr = sycl::exp(max_s - sc);
                sum_exp = sum_exp * corr + 1.f;
                acc *= corr;
                if (tid < hd) acc += vp[tid];
                max_s = sc;
            } else {
                const float w = sycl::exp(sc - max_s);
                sum_exp += w;
                if (tid < hd) acc += w * vp[tid];
            }
        }

        if (tid < hd) {
            const size_t oidx = (size_t)tok * (size_t)q_dim + (size_t)h * (size_t)hd + (size_t)tid;
            const float inv = 1.f / sycl::fmax(sum_exp, 1e-20f);
            out[oidx] = (acc * inv) * sigm(gate[oidx]);
        }
    });
}

int rsycl_ink_sigmoid_topk(rsycl_ctx* c, const float* logits, const float* bias, uint32_t* ids,
                           float* wts, int n_exp, int n_used, float scale, int t) {
    // 1 work-group per token; thread 0 does the small n_exp (128) top-k selection in registers.
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>((size_t)t * 32), range<1>(32)), [=](nd_item<1> it) {
            if (it.get_local_id(0) != 0) return;
            const int tok = (int)it.get_group(0);
            const float* row = logits + (size_t)tok * (size_t)n_exp;
            uint32_t* out_id = ids + (size_t)tok * (size_t)n_used;
            float* out_wt = wts + (size_t)tok * (size_t)n_used;

            constexpr int MAX_K = 16;
            uint32_t best_id[MAX_K];
            float best_score[MAX_K];
            float best_sig[MAX_K];
            const int k = n_used < MAX_K ? n_used : MAX_K;
            for (int j = 0; j < k; ++j) {
                best_id[j] = 0;
                best_score[j] = -std::numeric_limits<float>::infinity();
                best_sig[j] = 0.f;
            }
            for (int e = 0; e < n_exp; ++e) {
                const float s = sigm(row[e]);
                const float b = bias ? (s + bias[e]) : s;
                if (b > best_score[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && b > best_score[pos - 1]) {
                        best_score[pos] = best_score[pos - 1];
                        best_id[pos] = best_id[pos - 1];
                        best_sig[pos] = best_sig[pos - 1];
                        --pos;
                    }
                    best_score[pos] = b;
                    best_id[pos] = (uint32_t)e;
                    best_sig[pos] = s;
                }
            }
            float sum = 0.f;
            for (int j = 0; j < k; ++j) sum += best_sig[j];
            const float inv = (sum > 1e-20f) ? (scale / sum) : 0.f;
            for (int j = 0; j < k; ++j) {
                out_id[j] = best_id[j];
                out_wt[j] = best_sig[j] * inv;
            }
        });
    });
}

int rsycl_ink_add(rsycl_ctx* c, const float* x, float* y, int n) {
    return items(c, (size_t)n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < (size_t)n) y[i] += x[i];
    });
}

int rsycl_ink_softcap(rsycl_ctx* c, float* x, float cap, int n) {
    const float inv_cap = 1.f / cap;
    return items(c, (size_t)n, [=](nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < (size_t)n) x[i] = cap * sycl::tanh(x[i] * inv_cap);
    });
}

// Residual steering kernel: mode 0 = add (x += scale * dir), mode 1 = project (x -= scale * dot(x, dir) * dir).
int rsycl_ink_steer(rsycl_ctx* c, float* x, const float* dir, float scale, int mode, int t, int e) {
    if (t <= 0 || e <= 0 || scale == 0.f) return 0;
    if (mode == 0) {
        const size_t total = (size_t)t * (size_t)e;
        return items(c, total, [=](nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < total) x[i] += scale * dir[i % (size_t)e];
        });
    }
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>((size_t)t * WG), range<1>(WG)), [=](nd_item<1> it) {
            const int tok = (int)it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            float* row = x + (size_t)tok * (size_t)e;
            float acc = 0.f;
            for (int i = lid; i < e; i += (int)WG) acc += row[i] * dir[i];
            const float dot = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            const float k = scale * dot;
            for (int i = lid; i < e; i += (int)WG) row[i] -= k * dir[i];
        });
    });
}

// Interleaved multi-stream residual steering for NemoChonk (`streams[tok, e, s]`, ns contiguous).
int rsycl_nemo_steer_streams(
    rsycl_ctx* c, float* streams, const float* dir, float scale, int mode, int t, int e, int ns
) {
    if (t <= 0 || e <= 0 || ns <= 0 || scale == 0.f) return 0;
    if (mode == 0) {
        const size_t total = (size_t)t * (size_t)e * (size_t)ns;
        return items(c, total, [=](nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < total) {
                const size_t dim = (i / (size_t)ns) % (size_t)e;
                streams[i] += scale * dir[dim];
            }
        });
    }
    const size_t groups = (size_t)t * (size_t)ns;
    return run(c, [&](sycl::handler& h) {
        h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), [=](nd_item<1> it) {
            const int g = (int)it.get_group(0);
            const int tok = g / ns;
            const int s = g % ns;
            const int lid = (int)it.get_local_id(0);
            float* base = streams + (size_t)tok * (size_t)e * (size_t)ns + (size_t)s;
            float acc = 0.f;
            for (int i = lid; i < e; i += (int)WG) acc += base[(size_t)i * (size_t)ns] * dir[i];
            const float dot = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            const float k = scale * dot;
            for (int i = lid; i < e; i += (int)WG) base[(size_t)i * (size_t)ns] -= k * dir[i];
        });
    });
}

#endif

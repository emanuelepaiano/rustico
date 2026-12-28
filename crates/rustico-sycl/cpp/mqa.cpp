// NemoChonk's sparse attention on the device: the indexer's score of every cached cell, and the
// attention of all query heads over a list of cells of the single key/value head. Supports F32
// (ty=0), F16 (ty=1) and GGUF Q8_0 (ty=2, 34 bytes per 32 values) caches.
// Same steps as rustico-cpu `reference::nemochonk::{indexer_scores, mqa_attend}`; the host picks
// the top cells. No host stub: with RSYCL_STUB the functions return 3.
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_indexer_scores(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, int) { return 3; }
int rsycl_indexer_scores_kv(rsycl_ctx*, const float*, const float*, const void*, float*, int, int, int, int) {
    return 3;
}
int rsycl_indexer_scores_kv_batch(rsycl_ctx*, const float*, const float*, const void*, float*, int, int, int, int,
                                  int) {
    return 3;
}
int rsycl_mqa_attend(rsycl_ctx*, const float*, const float*, const float*, const uint32_t*, float*, float*, int, int,
                     int) {
    return 3;
}
int rsycl_mqa_attend_kv(rsycl_ctx*, const float*, const void*, const void*, const uint32_t*, float*, float*, int, int,
                        int, int, int) {
    return 3;
}
int rsycl_mqa_attend_prefill_kv(rsycl_ctx*, const float*, const void*, const void*, const uint32_t*, float*, float*,
                                int, int, int, int, int, int, int) {
    return 3;
}
int rsycl_kv_store(rsycl_ctx*, const float*, void*, int, int, int, int) { return 3; }
#else

#include "ctx.h"

namespace {
constexpr int SG = 16;
constexpr int KV_F32 = 0, KV_F16 = 1, KV_Q8_0 = 2;

inline float kv_load(const uint8_t* base, int row, int col, int dim, int ty) {
    if (ty == KV_F32) {
        return reinterpret_cast<const float*>(base)[(size_t)row * dim + col];
    }
    if (ty == KV_F16) {
        return (float)reinterpret_cast<const sycl::half*>(base)[(size_t)row * dim + col];
    }
    const size_t row_bytes = (size_t)(dim / 32) * 34;
    const uint8_t* blk = base + (size_t)row * row_bytes + (size_t)(col >> 5) * 34;
    const uint16_t bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float d = (float)sycl::bit_cast<sycl::half>(bits);
    return d * (float)(int8_t)blk[2 + (col & 31)];
}
}  // namespace

int rsycl_kv_store(rsycl_ctx* c, const float* src, void* dst, int pos, int rows, int dim, int ty) {
    if (rows < 1 || dim < 1 || pos < 0) return 2;
    if (ty == KV_Q8_0 && dim % 32 != 0) return 2;
    try {
        if (ty == KV_F32) {
            uint8_t* out = static_cast<uint8_t*>(dst) + (size_t)pos * dim * 4;
            rsycl_rec(c, c->q.memcpy(out, src, (size_t)rows * dim * 4));
            return 0;
        }
        if (ty == KV_F16) {
            sycl::half* out = static_cast<sycl::half*>(dst) + (size_t)pos * dim;
            const size_t n = (size_t)rows * dim;
            rsycl_rec(c, c->q.parallel_for(sycl::range<1>(n),
                                           [=](sycl::id<1> i) { out[i[0]] = sycl::half(src[i[0]]); }));
            return 0;
        }
        if (ty == KV_Q8_0) {
            const int blocks_per_row = dim / 32;
            const int total_blocks = rows * blocks_per_row;
            uint8_t* out = static_cast<uint8_t*>(dst) + (size_t)pos * blocks_per_row * 34;
            rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)total_blocks * SG, SG),
                                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int b = (int)it.get_group(0), l = (int)it.get_local_id(0);
                const float v0 = src[(size_t)b * 32 + l];
                const float v1 = src[(size_t)b * 32 + SG + l];
                const float amax = sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                                           sycl::maximum<float>());
                const sycl::half dh(amax / 127.0f);
                const float scale = (float)dh;
                const float id = scale == 0.0f ? 0.0f : 127.0f / amax;
                uint8_t* blk = out + (size_t)b * 34;
                if (l == 0) {
                    const uint16_t bits = sycl::bit_cast<uint16_t>(dh);
                    blk[0] = (uint8_t)(bits & 0xFFu);
                    blk[1] = (uint8_t)(bits >> 8);
                }
                blk[2 + l] = scale == 0.0f ? 0 : (uint8_t)(int8_t)sycl::rint(v0 * id);
                blk[2 + SG + l] = scale == 0.0f ? 0 : (uint8_t)(int8_t)sycl::rint(v1 * id);
            }));
            return 0;
        }
        return 2;
    } catch (...) {
        return 1;
    }
}

// score[c] = sum_h max(0, q_h . k_c) * w_h / sqrt(dim * heads)
int rsycl_indexer_scores_kv(rsycl_ctx* c, const float* q, const float* w, const void* index, float* score, int heads,
                            int dim, int cells, int index_ty) {
    if (dim % SG != 0 || heads < 1 || heads > 64 || cells < 1) return 2;
    if (index_ty != KV_F32 && index_ty != KV_F16) return 2;
    const uint8_t* idx_bytes = static_cast<const uint8_t*>(index);
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)cells * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int cell = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const float scale = 1.0f / sycl::sqrt((float)(dim * heads));
            float sum = 0.0f;
            for (int h = 0; h < heads; h++) {
                float dot = 0.0f;
                for (int i = lane; i < dim; i += SG) dot += q[h * dim + i] * kv_load(idx_bytes, cell, i, dim, index_ty);
                const float d = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
                sum += sycl::fmax(d, 0.0f) * (w[h] * scale);
            }
            if (lane == 0) score[cell] = sum;
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}

int rsycl_indexer_scores(rsycl_ctx* c, const float* q, const float* w, const float* index, float* score, int heads,
                         int dim, int cells) {
    return rsycl_indexer_scores_kv(c, q, w, index, score, heads, dim, cells, KV_F32);
}

// Batched indexer scores for `t` consecutive tokens starting at `pos`:
// score[tok * (pos + t) + cell] for cell <= pos + tok (0 beyond).
int rsycl_indexer_scores_kv_batch(rsycl_ctx* c, const float* q, const float* w, const void* index, float* score,
                                  int heads, int dim, int pos, int t, int index_ty) {
    if (dim % SG != 0 || heads < 1 || heads > 64 || t < 1 || pos < 0) return 2;
    if (index_ty != KV_F32 && index_ty != KV_F16) return 2;
    const int max_cells = pos + t;
    const uint8_t* idx_bytes = static_cast<const uint8_t*>(index);
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)t * max_cells * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t g = it.get_group(0);
            const int tok = (int)(g / max_cells), cell = (int)(g % max_cells);
            const int lane = (int)it.get_local_id(0);
            if (cell > pos + tok) {
                if (lane == 0) score[g] = 0.0f;
                return;
            }
            const float* qt = q + (size_t)tok * heads * dim;
            const float* wt = w + (size_t)tok * heads;
            const float scale = 1.0f / sycl::sqrt((float)(dim * heads));
            float sum = 0.0f;
            for (int h = 0; h < heads; h++) {
                float dot = 0.0f;
                for (int i = lane; i < dim; i += SG) {
                    dot += qt[(size_t)h * dim + i] * kv_load(idx_bytes, cell, i, dim, index_ty);
                }
                const float d = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
                sum += sycl::fmax(d, 0.0f) * (wt[h] * scale);
            }
            if (lane == 0) score[g] = sum;
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}

// out[h] = sum_i softmax_i(q_h . keys[cell_i] / sqrt(dim)) * values[cell_i], over n cells
// When ids == nullptr, cell_i = i (dense 0..n without uploading an ids table).
int rsycl_mqa_attend_kv(rsycl_ctx* c, const float* q, const void* keys, const void* values, const uint32_t* ids,
                        float* scratch, float* out, int heads, int dim, int n, int k_ty, int v_ty) {
    if (dim % SG != 0 || heads < 1 || n < 1) return 2;
    if (k_ty < 0 || k_ty > KV_Q8_0 || v_ty < 0 || v_ty > KV_Q8_0) return 2;
    const uint8_t* kb = static_cast<const uint8_t*>(keys);
    const uint8_t* vb = static_cast<const uint8_t*>(values);
    try {
        // logits, one work-group per (head, cell)
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)heads * n * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const int h = g / n, i = g % n;
            const int cell = ids ? (int)ids[i] : i;
            float dot = 0.0f;
            for (int j = lane; j < dim; j += SG) dot += q[(size_t)h * dim + j] * kv_load(kb, cell, j, dim, k_ty);
            const float d = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
            if (lane == 0) scratch[g] = d / sycl::sqrt((float)dim);
        }));
        // softmax of every head, in place
        const size_t wg = 8 * SG;
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)heads * wg, wg),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto group = it.get_group();
            const int h = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            float* l = scratch + (size_t)h * n;
            float m = -3.402823e38f;
            for (int i = lane; i < n; i += (int)wg) m = sycl::fmax(m, l[i]);
            m = sycl::reduce_over_group(group, m, sycl::maximum<float>());
            float sum = 0.0f;
            for (int i = lane; i < n; i += (int)wg) {
                l[i] = sycl::exp(l[i] - m);
                sum += l[i];
            }
            sum = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            for (int i = lane; i < n; i += (int)wg) l[i] /= sum;
        }));
        // weighted sum of the values: a sub-group per (head, 16 columns), a lane per column
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)heads * dim, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int at = (int)it.get_global_id(0), h = at / dim, j = at % dim;
            const float* p = scratch + (size_t)h * n;
            float sum = 0.0f;
            for (int i = 0; i < n; i++) {
                const int cell = ids ? (int)ids[i] : i;
                sum += p[i] * kv_load(vb, cell, j, dim, v_ty);
            }
            out[at] = sum;
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}

int rsycl_mqa_attend(rsycl_ctx* c, const float* q, const float* keys, const float* values, const uint32_t* ids,
                     float* scratch, float* out, int heads, int dim, int n) {
    return rsycl_mqa_attend_kv(c, q, keys, values, ids, scratch, out, heads, dim, n, KV_F32, KV_F32);
}

// Batched MQA attention for `t` consecutive tokens starting at `pos`.
// - Dense causal (`ids == nullptr`): token `tok` attends to `0 .. pos + tok + 1`; `stride = pos + t`.
// - Sparse (`ids != nullptr`): token `tok` attends to `n` cells `ids[tok * n + i]`; `stride = n`.
int rsycl_mqa_attend_prefill_kv(rsycl_ctx* c, const float* q, const void* keys, const void* values,
                                const uint32_t* ids, float* scratch, float* out, int heads, int dim, int pos, int t,
                                int n, int k_ty, int v_ty) {
    if (dim % SG != 0 || heads < 1 || t < 1 || n < 1) return 2;
    if (k_ty < 0 || k_ty > KV_Q8_0 || v_ty < 0 || v_ty > KV_Q8_0) return 2;
    const int stride = ids ? n : (pos + t);
    const uint8_t* kb = static_cast<const uint8_t*>(keys);
    const uint8_t* vb = static_cast<const uint8_t*>(values);
    try {
        // 1. Logits: one sub-group per (tok, head, cell_slot)
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)t * heads * stride * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t g = it.get_group(0);
            const int lane = (int)it.get_local_id(0);
            const int i = (int)(g % stride);
            const size_t th = g / stride;
            const int tok = (int)(th / heads), h = (int)(th % heads);
            const int n_tok = ids ? n : (pos + tok + 1);
            if (i >= n_tok) return;
            const int cell = ids ? (int)ids[(size_t)tok * n + i] : i;
            const float* qh = q + ((size_t)tok * heads + h) * dim;
            float dot = 0.0f;
            for (int j = lane; j < dim; j += SG) dot += qh[j] * kv_load(kb, cell, j, dim, k_ty);
            const float d = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
            if (lane == 0) scratch[g] = d / sycl::sqrt((float)dim);
        }));
        // 2. Softmax: one work-group per (tok, head)
        const size_t wg = 8 * SG;
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)t * heads * wg, wg),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto group = it.get_group();
            const size_t th = it.get_group(0);
            const int tok = (int)(th / heads);
            const int lane = (int)it.get_local_id(0);
            const int n_tok = ids ? n : (pos + tok + 1);
            float* l = scratch + th * stride;
            float m = -3.402823e38f;
            for (int i = lane; i < n_tok; i += (int)wg) m = sycl::fmax(m, l[i]);
            m = sycl::reduce_over_group(group, m, sycl::maximum<float>());
            float sum = 0.0f;
            for (int i = lane; i < n_tok; i += (int)wg) {
                l[i] = sycl::exp(l[i] - m);
                sum += l[i];
            }
            sum = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            for (int i = lane; i < n_tok; i += (int)wg) l[i] /= sum;
        }));
        // 3. Weighted sum of values: one lane per (tok, head, col)
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)t * heads * dim, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t at = it.get_global_id(0);
            const int j = (int)(at % dim);
            const size_t th = at / dim;
            const int tok = (int)(th / heads);
            const int n_tok = ids ? n : (pos + tok + 1);
            const float* p = scratch + th * stride;
            float sum = 0.0f;
            for (int i = 0; i < n_tok; i++) {
                const int cell = ids ? (int)ids[(size_t)tok * n + i] : i;
                sum += p[i] * kv_load(vb, cell, j, dim, v_ty);
            }
            out[at] = sum;
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}
#endif

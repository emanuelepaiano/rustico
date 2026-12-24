// NemoChonk's sparse attention on the device: the indexer's score of every cached cell, and the
// attention of all query heads over a list of cells of the single key/value head. f32 cache.
// Same steps as rustico-cpu `reference::nemochonk::{indexer_scores, mqa_attend}`; the host picks
// the top cells. No host stub: with RSYCL_STUB the functions return 3.
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_indexer_scores(rsycl_ctx*, const float*, const float*, const float*, float*, int, int, int) { return 3; }
int rsycl_mqa_attend(rsycl_ctx*, const float*, const float*, const float*, const uint32_t*, float*, float*, int, int,
                     int) {
    return 3;
}
#else

#include "ctx.h"

namespace {
constexpr int SG = 16;
}

// score[c] = sum_h max(0, q_h . k_c) * w_h / sqrt(dim * heads)
int rsycl_indexer_scores(rsycl_ctx* c, const float* q, const float* w, const float* index, float* score, int heads,
                         int dim, int cells) {
    if (dim % SG != 0 || heads < 1 || heads > 64 || cells < 1) return 2;
    try {
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)cells * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int cell = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const float* k = index + (size_t)cell * dim;
            const float scale = 1.0f / sycl::sqrt((float)(dim * heads));
            float sum = 0.0f;
            for (int h = 0; h < heads; h++) {
                float dot = 0.0f;
                for (int i = lane; i < dim; i += SG) dot += q[h * dim + i] * k[i];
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

// out[h] = sum_i softmax_i(q_h . keys[ids[i]] / sqrt(dim)) * values[ids[i]], over n cells
int rsycl_mqa_attend(rsycl_ctx* c, const float* q, const float* keys, const float* values, const uint32_t* ids,
                     float* scratch, float* out, int heads, int dim, int n) {
    if (dim % SG != 0 || heads < 1 || n < 1) return 2;
    try {
        // logits, one work-group per (head, cell)
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>((size_t)heads * n * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int g = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            const int h = g / n, i = g % n;
            const float* k = keys + (size_t)ids[i] * dim;
            float dot = 0.0f;
            for (int j = lane; j < dim; j += SG) dot += q[(size_t)h * dim + j] * k[j];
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
            for (int i = 0; i < n; i++) sum += p[i] * values[(size_t)ids[i] * dim + j];
            out[at] = sum;
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}
#endif

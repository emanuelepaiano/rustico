// Tiled matrix-matrix products for the prefill: y[t][r] = sum_c W[r][c] * x[t][c] for many tokens,
// for every GGUF type of cpp/dequant.h, and the same per expert for the MoE (tokens grouped by
// expert). A work-group computes 64 rows x 64 tokens: the weight tile is decoded once into local
// memory and reused by the 64 tokens, which is what makes the quantized decode affordable.
// No host stub (D-042): with RSYCL_STUB the functions return 3.
#include "dequant.h"
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_gemm(rsycl_ctx*, int, const void*, const float*, float*, int, int, int, const uint32_t*) { return 3; }
int rsycl_gemm_ids(rsycl_ctx*, int, const void*, const float*, float*, const uint32_t*, const uint32_t*, int, int, int,
                   int, int, const uint32_t*) {
    return 3;
}
int rsycl_moe_sort(rsycl_ctx*, const uint32_t*, uint32_t*, uint32_t*, uint32_t*, int, int) { return 3; }
#else

#include "ctx.h"

using sycl::nd_item;
using sycl::nd_range;
using sycl::range;

namespace {

constexpr int TM = 64, TN = 128, KC = 32;
// local-memory row strides, padded by one so the transposed stores do not hit a single bank
constexpr int WS = TM + 1, XS = TN + 1;  // tile: rows x tokens, k per step

// Groups: `ngroups` weight matrices of rows x cols (consecutive in `w`); group g owns the tokens
// perm[offs[g] .. offs[g+1]) (their x row is perm[i] / xdiv and they write y row perm[i]); without
// `perm` there is one group with `count` tokens and x/y rows are the token index.
template <int T>
int gemm_t(rsycl_ctx* c, const uint8_t* w, const float* x, float* y, const uint32_t* perm, const uint32_t* offs,
           int rows, int cols, int count, int xdiv, int ngroups, const uint32_t* tab) {
    constexpr int BB = rd::block_bytes(T), BV = rd::block_vals(T);
    const size_t row_bytes = (size_t)(cols / BV) * BB;
    const size_t tt = ((size_t)count + TN - 1) / TN, rt = ((size_t)rows + TM - 1) / TM;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ws(range<1>(KC * WS), h);
            sycl::local_accessor<float, 1> xs(range<1>(KC * XS), h);
            h.parallel_for(nd_range<3>(range<3>((size_t)ngroups, tt * 16, rt * 16), range<3>(1, 16, 16)),
                           [=](nd_item<3> it) {
                const int g = (int)it.get_group(0);
                const int tbase = (int)it.get_group(1) * TN, r0 = (int)it.get_group(2) * TM;
                const uint32_t base = perm ? offs[g] : 0;
                const int cnt = perm ? (int)(offs[g + 1] - offs[g]) : count;
                if (tbase >= cnt) return;  // uniform over the group: no barrier is skipped
                const uint8_t* wg = w + (size_t)g * rows * row_bytes;
                const int tid = (int)(it.get_local_id(1) * 16 + it.get_local_id(2));
                // lanes of a sub-group differ in `ty` (the row), sub-groups in `tx` (the 8 tokens): a sub-group
                // whose tokens are all past the end of the expert's list skips the multiply-adds
                const int ty = (int)it.get_local_id(2), tx = (int)it.get_local_id(1);
                const bool active = tbase + tx * 8 < cnt;
                const int lr = tid >> 2, seg = (tid & 3) * 8;  // loader: row/token and k segment
                const int r = r0 + lr;
                const uint8_t* wrow = wg + (size_t)(r < rows ? r : 0) * row_bytes;
                const float* xrow[2] = {nullptr, nullptr};
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    const int tl = tbase + lr + h2 * 64;
                    if (tl < cnt) xrow[h2] = x + (size_t)(perm ? perm[base + tl] / (uint32_t)xdiv : (uint32_t)tl) * cols;
                }
                float acc[4][8] = {};
                for (int k0 = 0; k0 < cols; k0 += KC) {
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) wv[i] = 0.f;
                    if (r < rows) {
                        const int kg = k0 + seg;
                        if constexpr (BV >= 32) rd::val8<T>(wrow + (size_t)(kg / BV) * BB, tab, (uint32_t)(kg % BV), wv);
                        else
                            for (int i = 0; i < 8; i++) wv[i] = rd::val<T>(wrow + (size_t)((kg + i) / BV) * BB, tab, (uint32_t)((kg + i) % BV));
                    }
#pragma unroll
                    for (int i = 0; i < 8; i++) ws[(seg + i) * WS + lr] = wv[i];
#pragma unroll
                    for (int h2 = 0; h2 < 2; h2++) {
                        sycl::float4 v0(0.f), v1(0.f);
                        if (xrow[h2]) {
                            v0 = *reinterpret_cast<const sycl::float4*>(xrow[h2] + k0 + seg);
                            v1 = *reinterpret_cast<const sycl::float4*>(xrow[h2] + k0 + seg + 4);
                        }
                        const int tt2 = lr + h2 * 64;
                        xs[(seg + 0) * XS + tt2] = v0.x();
                        xs[(seg + 1) * XS + tt2] = v0.y();
                        xs[(seg + 2) * XS + tt2] = v0.z();
                        xs[(seg + 3) * XS + tt2] = v0.w();
                        xs[(seg + 4) * XS + tt2] = v1.x();
                        xs[(seg + 5) * XS + tt2] = v1.y();
                        xs[(seg + 6) * XS + tt2] = v1.z();
                        xs[(seg + 7) * XS + tt2] = v1.w();
                    }
                    sycl::group_barrier(it.get_group());
                    if (active) {
#pragma unroll
                    for (int kk = 0; kk < KC; kk++) {
                        float a[4], b[8];
#pragma unroll
                        for (int i = 0; i < 4; i++) a[i] = ws[kk * WS + i * 16 + ty];
#pragma unroll
                        for (int j = 0; j < 8; j++) b[j] = xs[kk * XS + tx * 8 + j];
#pragma unroll
                        for (int i = 0; i < 4; i++)
#pragma unroll
                            for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j];
                    }
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (!active) return;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int t = tbase + tx * 8 + j;
                    if (t >= cnt) continue;
                    const size_t yr = perm ? perm[base + t] : (uint32_t)t;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int rr = r0 + i * 16 + ty;
                        if (rr < rows) y[yr * rows + rr] = acc[i][j];
                    }
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int gemm_dispatch(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* perm,
                  const uint32_t* offs, int rows, int cols, int count, int xdiv, int ngroups, const uint32_t* tab) {
    if (type < 0 || type >= rd::N_TYPES || cols % KC != 0 || cols % rd::block_vals(type) != 0) return 2;
    if (count <= 0 || rows <= 0 || ngroups <= 0) return 0;
    const uint8_t* wb = static_cast<const uint8_t*>(w);
#define G(T) case rd::T: return gemm_t<rd::T>(c, wb, x, y, perm, offs, rows, cols, count, xdiv, ngroups, tab)
    switch (type) {
        G(F32); G(F16); G(BF16); G(Q8_0); G(Q4_K); G(Q5_K); G(Q6_K); G(IQ4_XS); G(IQ2_XXS); G(IQ2_XS);
        G(IQ2_S); G(IQ3_XXS); G(IQ3_S); G(IQ1_S); G(Q4_0);
        default: return gemm_t<rd::IQ1_M>(c, wb, x, y, perm, offs, rows, cols, count, xdiv, ngroups, tab);
    }
#undef G
}

}  // namespace

int rsycl_gemm(rsycl_ctx* c, int type, const void* w, const float* x, float* y, int rows, int cols, int tokens,
               const uint32_t* tab) {
    return gemm_dispatch(c, type, w, x, y, nullptr, nullptr, rows, cols, tokens, 1, 1, tab);
}

// `max_count`: an upper bound of the tokens of one expert (the number of tokens of the batch).
int rsycl_gemm_ids(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* perm,
                   const uint32_t* offs, int rows, int cols, int max_count, int xdiv, int n_expert,
                   const uint32_t* tab) {
    return gemm_dispatch(c, type, w, x, y, perm, offs, rows, cols, max_count, xdiv, n_expert, tab);
}

// Counting sort of the slots by expert: perm lists the slots grouped by expert, offs[e]..offs[e+1]
// the range of expert e; `act` (optional, min(slots, n_expert) entries) the experts with slots, in
// order, then RSYCL_NO_EXPERT. One work-group.
int rsycl_moe_sort(rsycl_ctx* c, const uint32_t* ids, uint32_t* perm, uint32_t* offs, uint32_t* act, int slots,
                   int n_expert) {
    if (n_expert <= 0 || n_expert > 1024) return 2;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            constexpr int WGS = 256;
            sycl::local_accessor<uint32_t, 1> cnt(range<1>(1025), h);
            sycl::local_accessor<uint32_t, 1> cur(range<1>(1024), h);
            h.parallel_for(nd_range<1>(range<1>(WGS), range<1>(WGS)), [=](nd_item<1> it) {
                const int lane = (int)it.get_local_id(0);
                for (int e = lane; e <= n_expert; e += WGS) cnt[e] = 0;
                sycl::group_barrier(it.get_group());
                for (int s = lane; s < slots; s += WGS) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(cnt[ids[s]])
                        .fetch_add(1u);
                }
                sycl::group_barrier(it.get_group());
                // offsets: each lane owns 4 consecutive experts (n_expert <= 4 * WGS), an exclusive
                // scan over the lanes gives their start; the same for the list of experts with slots
                const int e0 = lane * 4;
                uint32_t mine = 0, used = 0;
                for (int i = 0; i < 4; i++)
                    if (e0 + i < n_expert) {
                        mine += cnt[e0 + i];
                        used += cnt[e0 + i] > 0;
                    }
                uint32_t run = sycl::exclusive_scan_over_group(it.get_group(), mine, sycl::plus<uint32_t>());
                uint32_t a = sycl::exclusive_scan_over_group(it.get_group(), used, sycl::plus<uint32_t>());
                const uint32_t nused = sycl::reduce_over_group(it.get_group(), used, sycl::plus<uint32_t>());
                for (int i = 0; i < 4; i++) {
                    const int e = e0 + i;
                    if (e >= n_expert) break;
                    const uint32_t k = cnt[e];
                    offs[e] = run;
                    cur[e] = run;
                    run += k;
                    if (act && k > 0) act[a++] = (uint32_t)e;
                }
                if (lane == 0) offs[n_expert] = (uint32_t)slots;
                if (act) {
                    const int na = slots < n_expert ? slots : n_expert;
                    for (int i = (int)nused + lane; i < na; i += WGS) act[i] = RSYCL_NO_EXPERT;
                }
                sycl::group_barrier(it.get_group());
                for (int s = lane; s < slots; s += WGS) {
                    const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                        sycl::memory_scope::work_group,
                                                        sycl::access::address_space::local_space>(cur[ids[s]])
                                           .fetch_add(1u);
                    perm[p] = (uint32_t)s;
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

#endif

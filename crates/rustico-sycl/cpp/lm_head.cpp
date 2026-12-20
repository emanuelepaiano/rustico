// Two-stage lm_head for large vocabularies (Fase 2, S2.4):
//   1. Load-time GPU repack (`rsycl_repack_lm_head_w4`): quantizes the full `rows x cols` head
//      (e.g. 248320 x 2048 Q6_K) into W4G128 VNNI [128 k x 16 n] tiles (~262 MB, 4.125 bpw).
//   2. Stage 1 (`rsycl_lm_head_w4_tilemax`): ESIMD xmx::dpas<8, M> (M in {1,2,3,4,8}, L1 streaming /
//      L2 uncached, zero SLM/barriers) computes per-tile maxima (15,520 floats/row instead of 248,320).
//   3. Stage 2 (`rsycl_lm_head_top_tiles`): selects the top-T candidate tiles per row (e.g. T=24 ->
//      384 candidate tokens/row) deterministically on device (~4 us).
//   4. Stage 3 (`rsycl_lm_head_rescore_argmax`): evaluates exact original-weight dot products (`Q6_K`
//      etc.) ONLY on the T*16 candidate rows and reduces argmax on device into `(id, val_bits)` pairs
//      (8 bytes/row, single D2H). Bit-identical per row across tokens = 1..8.
#include "dequant.h"
#include "rsycl.h"

#ifdef RSYCL_STUB

int rsycl_repack_lm_head_w4(rsycl_ctx*, int, const void*, void*, void*, int, int, const uint32_t*) { return 3; }
int rsycl_lm_head_w4_tilemax(rsycl_ctx*, const void*, const void*, const float*, float*, int, int, int) { return 3; }
int rsycl_lm_head_top_tiles(rsycl_ctx*, const float*, uint32_t*, int, int, int) { return 3; }
int rsycl_lm_head_rescore_argmax(rsycl_ctx*, int, const void*, const float*, const uint32_t*, float*, uint32_t*,
                                 uint32_t*, int, int, int, int, const uint32_t*) {
    return 3;
}
int rsycl_lm_head_rescore_cands(rsycl_ctx*, int, const void*, const float*, const uint32_t*, uint32_t*, int, int, int,
                                int, const uint32_t*) {
    return 3;
}
int rsycl_lm_head_w4_draft_argmax(rsycl_ctx*, const void*, const void*, const float*, float*, uint32_t*, uint32_t*, int,
                                  int, int, int, int) {
    return 3;
}
int rsycl_lm_head_w4_draft_topk(rsycl_ctx*, const void*, const void*, const float*, float*, uint32_t*, uint32_t*, int,
                                int, int, int, int, int) {
    return 3;
}

#else

#include <algorithm>
#include <cmath>
#include <sycl/ext/intel/esimd.hpp>

#include "ctx.h"

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kW = 16;
constexpr int kKCall = 16;
constexpr int kGroup = 128;
constexpr int kCalls = kGroup / kKCall;            // 8
constexpr int kW4BlockBytes = kGroup * kW / 2;     // 1024
constexpr int kCallBytes = kW4BlockBytes / kCalls; // 128

constexpr auto kW4PastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

template <int T>
int launch_repack_w4(rsycl_ctx* c, const void* w_src, void* codes_dst, void* scales_dst, int rows, int cols,
                     const uint32_t* tables) {
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    const int bvals = rd::block_vals(T);
    const int bbytes = rd::block_bytes(T);
    const size_t row_bytes = (size_t)(cols / bvals) * (size_t)bbytes;
    const uint8_t* wb = static_cast<const uint8_t*>(w_src);
    uint8_t* cb = static_cast<uint8_t*>(codes_dst);
    sycl::half* sb = static_cast<sycl::half*>(scales_dst);
    const size_t total_wg = (size_t)n_pad * (size_t)groups;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> qbuf(sycl::range<1>(kGroup), h);
            h.parallel_for(sycl::nd_range<1>(total_wg * kGroup, kGroup), [=](sycl::nd_item<1> it) {
                const size_t gid = it.get_group(0);
                const int g = (int)(gid % (size_t)groups);
                const int r = (int)(gid / (size_t)groups);
                const int k = (int)it.get_local_id(0);  // 0..127
                float v = 0.f;
                if (r < rows) {
                    const uint8_t* rb = wb + (size_t)r * row_bytes;
                    const int col = g * kGroup + k;
                    const int blk = col / bvals;
                    const uint32_t off = (uint32_t)(col - blk * bvals);
                    v = rd::val<T>(rb + (size_t)blk * bbytes, tables, off);
                }
                const float amax = sycl::reduce_over_group(it.get_group(), sycl::fabs(v), sycl::maximum<float>());
                const sycl::half sc_h = (amax > 0.f) ? sycl::half(amax / 7.f) : sycl::half(0.f);
                const float sc = (float)sc_h;
                const float inv = (sc > 0.f) ? (1.f / sc) : 0.f;
                const int q = (r < rows && sc > 0.f) ? (int)sycl::clamp(sycl::rint(v * inv), -7.f, 7.f) : 0;
                qbuf[k] = (uint8_t)(q + 8);
                sycl::group_barrier(it.get_group());
                if (k == 0) {
                    const int t = r / kW;
                    const int lane = r % kW;
                    sb[((size_t)t * groups + g) * kW + lane] = sc_h;
                }
                if (k < 64) {
                    const int t = r / kW;
                    const int lane = r % kW;
                    uint8_t* out_blk = cb + ((size_t)t * groups + g) * kW4BlockBytes;
                    out_blk[k * kW + lane] = (uint8_t)(qbuf[2 * k] | (qbuf[2 * k + 1] << 4));
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <int M>
inline void w4_g128_accum(esimd::simd<float, M * kW>& acc, const uint8_t* wp,
                          esimd::simd<bf16, M * kGroup> a_grp, esimd::simd<float, kW> scale) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, M * kW> gsum(0.f);
#pragma unroll
    for (int j = 0; j < kCalls; ++j) {
        const esimd::simd<uint8_t, kCallBytes> bytes =
            esimd::block_load<uint8_t, kCallBytes>(wp + j * kCallBytes, kW4PastL2);
        const esimd::simd<int16_t, kCallBytes> lo = esimd::simd<int16_t, kCallBytes>(bytes & 15) - 8;
        const esimd::simd<int16_t, kCallBytes> hi = esimd::simd<int16_t, kCallBytes>(bytes >> 4) - 8;
        esimd::simd<bf16, 2 * kCallBytes> b;
        b.template select<kCallBytes, 2>(0) = esimd::simd<float, kCallBytes>(lo);
        b.template select<kCallBytes, 2>(1) = esimd::simd<float, kCallBytes>(hi);
        esimd::simd<bf16, M * kKCall> at;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            at.template select<kKCall, 1>(r * kKCall) = a_grp.template select<kKCall, 1>(r * kGroup + j * kKCall);
        }
        gsum = xmx::dpas<8, M, float, float, bf16, bf16>(gsum, b, at);
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const esimd::simd<float, kW> row_g = gsum.template select<kW, 1>(r * kW);
        const esimd::simd<float, kW> row_a = acc.template select<kW, 1>(r * kW);
        acc.template select<kW, 1>(r * kW) = row_a + row_g * scale;
    }
}

template <int M>
class LmHeadW4TileMaxK;

template <int M>
int launch_w4_tilemax(rsycl_ctx* c, const uint8_t* codes, const sycl::half* scales, const float* x, float* tile_max,
                      int rows, int cols, int mc) {
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    constexpr int kWg = 16;
    const size_t global_tiles = ((size_t)(tiles + kWg - 1) / kWg) * kWg;
    constexpr int kAcc = M * kW;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<LmHeadW4TileMaxK<M>>(
                sycl::nd_range<1>(global_tiles, kWg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int t = (int)it.get_global_id(0);
                    if (t >= tiles) return;
                    const int col0 = t * kW;
                    const uint8_t* t_codes = codes + (size_t)t * groups * kW4BlockBytes;
                    const sycl::half* t_scales = scales + (size_t)t * groups * kW;
                    esimd::simd<float, kAcc> acc(0.f);
                    for (int g = 0; g < groups; ++g) {
                        if (g + 1 < groups) {
                            const uint8_t* nb = t_codes + (size_t)(g + 1) * kW4BlockBytes;
#pragma unroll
                            for (int p = 0; p < kW4BlockBytes / 256; ++p) {
                                esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t*>(nb + p * 256),
                                                              kW4PastL2);
                            }
                        }
                        esimd::simd<bf16, M * kGroup> a;
#pragma unroll
                        for (int r = 0; r < M; ++r) {
                            const int rr = (r < mc) ? r : (mc - 1);
                            const float* xp = x + (size_t)rr * cols + (size_t)g * kGroup;
                            a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(xp);
                            a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(xp + 64);
                        }
                        const uint8_t* wp = t_codes + (size_t)g * kW4BlockBytes;
                        const esimd::simd<float, kW> sc =
                            esimd::block_load<sycl::half, kW>(t_scales + (size_t)g * kW);
                        w4_g128_accum<M>(acc, wp, a, sc);
                    }
                    const bool full_tile = (col0 + kW <= rows);
                    const int valid = full_tile ? kW : (rows - col0);
#pragma unroll
                    for (int r = 0; r < M; ++r) {
                        if (r >= mc) break;
                        esimd::simd<float, kW> rv = acc.template select<kW, 1>(r * kW);
                        float mx;
                        if (full_tile) {
                            mx = esimd::hmax<float>(rv);
                        } else {
                            mx = -3.4e38f;
                            for (int l = 0; l < valid; ++l) {
                                const float v = (float)rv[l];
                                if (v > mx) mx = v;
                            }
                        }
                        tile_max[(size_t)r * tiles + t] = mx;
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <int T>
int launch_rescore_argmax(rsycl_ctx* c, const void* w_raw, const float* x, const uint32_t* top_tiles, float* part_vals,
                          uint32_t* part_ids, uint32_t* out_pairs, int rows, int cols, int top_t, int tokens,
                          const uint32_t* tables) {
    const int bvals = rd::block_vals(T);
    const int bbytes = rd::block_bytes(T);
    const size_t row_bytes = (size_t)(cols / bvals) * (size_t)bbytes;
    const uint8_t* wb = static_cast<const uint8_t*>(w_raw);
    constexpr int SG = 16;
    constexpr int WG = kW * SG;  // 256: 16 sub-groups of 16 lanes, one sub-group per row in a 16-row tile.
    try {
        // Stage 3a: exact dot product on each of the `top_t` candidate tiles per token row.
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(kW), h);
            sycl::local_accessor<uint32_t, 1> si(sycl::range<1>(kW), h);
            h.parallel_for(
                sycl::nd_range<1>((size_t)tokens * (size_t)top_t * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const size_t g = it.get_group(0);
                    const int r = (int)(g / (size_t)top_t);
                    const int tt = (int)(g % (size_t)top_t);
                    const int lid = (int)it.get_local_id(0);
                    const int row_in_tile = lid / SG;
                    const int lane = lid % SG;
                    auto sg = it.get_sub_group();
                    const uint32_t tile = top_tiles[(size_t)r * top_t + tt];
                    const uint32_t row = tile * (uint32_t)kW + (uint32_t)row_in_tile;
                    float val = -3.4e38f;
                    if ((int)row < rows) {
                        const uint8_t* rb = wb + (size_t)row * row_bytes;
                        const float* xr = x + (size_t)r * cols;
                        float acc = 0.f;
                        for (int col = lane; col < cols; col += SG) {
                            const int blk = col / bvals;
                            const uint32_t off = (uint32_t)(col - blk * bvals);
                            acc += rd::val<T>(rb + (size_t)blk * bbytes, tables, off) * xr[col];
                        }
                        val = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    }
                    if (lane == 0) {
                        sv[row_in_tile] = val;
                        si[row_in_tile] = ((int)row < rows) ? row : 0xFFFFFFFFu;
                    }
                    sycl::group_barrier(it.get_group());
                    if (row_in_tile == 0) {
                        float bv = sv[lane];
                        uint32_t bi = si[lane];
#pragma unroll
                        for (uint32_t off = SG / 2; off > 0; off >>= 1) {
                            const float ov = sycl::shift_group_left(sg, bv, off);
                            const uint32_t oi = sycl::shift_group_left(sg, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0) {
                            part_vals[(size_t)r * top_t + tt] = bv;
                            part_ids[(size_t)r * top_t + tt] = bi;
                        }
                    }
                });
        }));
        // Stage 3b: reduce `top_t` tile winners per token row into packed `(id, float_bits)` pairs.
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)tokens * SG, SG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const int r = (int)it.get_group(0);
                    const int lane = (int)it.get_local_id(0);
                    auto sg = it.get_sub_group();
                    float bv = -3.4e38f;
                    uint32_t bi = 0xFFFFFFFFu;
                    for (int tt = lane; tt < top_t; tt += SG) {
                        const float v = part_vals[(size_t)r * top_t + tt];
                        const uint32_t id = part_ids[(size_t)r * top_t + tt];
                        if (v > bv || (v == bv && id < bi)) {
                            bv = v;
                            bi = id;
                        }
                    }
#pragma unroll
                    for (uint32_t off = SG / 2; off > 0; off >>= 1) {
                        const float ov = sycl::shift_group_left(sg, bv, off);
                        const uint32_t oi = sycl::shift_group_left(sg, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0) {
                        out_pairs[2 * r] = bi;
                        out_pairs[2 * r + 1] = sycl::bit_cast<uint32_t>(bv);
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <int T>
int launch_rescore_cands(rsycl_ctx* c, const void* w_raw, const float* x, const uint32_t* top_tiles,
                         uint32_t* out_pairs, int rows, int cols, int top_t, int tokens, const uint32_t* tables) {
    const int bvals = rd::block_vals(T);
    const int bbytes = rd::block_bytes(T);
    const size_t row_bytes = (size_t)(cols / bvals) * (size_t)bbytes;
    const uint8_t* wb = static_cast<const uint8_t*>(w_raw);
    constexpr int SG = 16;
    constexpr int WG = kW * SG;  // 256: 16 sub-groups of 16 lanes, one sub-group per candidate row
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)tokens * (size_t)top_t * WG, WG),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const size_t g = it.get_group(0);
                    const int r = (int)(g / (size_t)top_t);
                    const int tt = (int)(g % (size_t)top_t);
                    const int lid = (int)it.get_local_id(0);
                    const int row_in_tile = lid / SG;
                    const int lane = lid % SG;
                    auto sg = it.get_sub_group();
                    const uint32_t tile = top_tiles[(size_t)r * top_t + tt];
                    const uint32_t row = tile * (uint32_t)kW + (uint32_t)row_in_tile;
                    float val = -3.4e38f;
                    if ((int)row < rows) {
                        const uint8_t* rb = wb + (size_t)row * row_bytes;
                        const float* xr = x + (size_t)r * cols;
                        float acc = 0.f;
                        for (int col = lane; col < cols; col += SG) {
                            const int blk = col / bvals;
                            const uint32_t off = (uint32_t)(col - blk * bvals);
                            acc += rd::val<T>(rb + (size_t)blk * bbytes, tables, off) * xr[col];
                        }
                        val = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    }
                    if (lane == 0) {
                        const size_t idx = ((size_t)r * (size_t)top_t + (size_t)tt) * (size_t)kW + (size_t)row_in_tile;
                        out_pairs[2 * idx] = ((int)row < rows) ? row : 0xFFFFFFFFu;
                        out_pairs[2 * idx + 1] = sycl::bit_cast<uint32_t>(val);
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

int rsycl_repack_lm_head_w4(rsycl_ctx* c, int type, const void* w_src, void* codes_dst, void* scales_dst, int rows,
                            int cols, const uint32_t* tables) {
    if (rows <= 0 || cols <= 0 || (cols % kGroup) != 0) return 2;
    if (type < 0 || type >= rd::N_TYPES || (cols % rd::block_vals(type)) != 0) return 2;
    switch (type) {
        case rd::F32: return launch_repack_w4<rd::F32>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::F16: return launch_repack_w4<rd::F16>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::BF16: return launch_repack_w4<rd::BF16>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::Q8_0: return launch_repack_w4<rd::Q8_0>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::Q4_K: return launch_repack_w4<rd::Q4_K>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::Q5_K: return launch_repack_w4<rd::Q5_K>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::Q6_K: return launch_repack_w4<rd::Q6_K>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        case rd::Q4_0: return launch_repack_w4<rd::Q4_0>(c, w_src, codes_dst, scales_dst, rows, cols, tables);
        default: return 2;
    }
}

int rsycl_lm_head_w4_tilemax(rsycl_ctx* c, const void* codes, const void* scales, const float* x, float* tile_max,
                             int rows, int cols, int tokens) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || (cols % kGroup) != 0) return 2;
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const auto* cb = static_cast<const uint8_t*>(codes);
    const auto* sb = static_cast<const sycl::half*>(scales);
    for (int r0 = 0; r0 < tokens; r0 += 8) {
        const int mc = std::min(8, tokens - r0);
        const float* xc = x + (size_t)r0 * cols;
        float* tc = tile_max + (size_t)r0 * tiles;
        int rc = 0;
        switch (mc) {
            case 1: rc = launch_w4_tilemax<1>(c, cb, sb, xc, tc, rows, cols, 1); break;
            case 2: rc = launch_w4_tilemax<2>(c, cb, sb, xc, tc, rows, cols, 2); break;
            case 3: rc = launch_w4_tilemax<3>(c, cb, sb, xc, tc, rows, cols, 3); break;
            case 4: rc = launch_w4_tilemax<4>(c, cb, sb, xc, tc, rows, cols, 4); break;
            default: rc = launch_w4_tilemax<8>(c, cb, sb, xc, tc, rows, cols, mc); break;
        }
        if (rc != 0) return rc;
    }
    return 0;
}

int rsycl_lm_head_top_tiles(rsycl_ctx* c, const float* tile_max, uint32_t* top_tiles, int tiles, int top_t, int rows) {
    if (rows <= 0 || tiles <= 0 || top_t <= 0 || top_t > 64 || top_t > tiles) return 2;
    constexpr int WG = 256;
    constexpr int KLOC = 3;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> cv(sycl::range<1>(WG * KLOC), h);
            sycl::local_accessor<uint32_t, 1> ct(sycl::range<1>(WG * KLOC), h);
            sycl::local_accessor<float, 1> rv(sycl::range<1>(WG), h);
            sycl::local_accessor<uint32_t, 1> rt(sycl::range<1>(WG), h);
            sycl::local_accessor<uint32_t, 1> rslot(sycl::range<1>(WG), h);
            h.parallel_for(sycl::nd_range<1>((size_t)rows * WG, WG), [=](sycl::nd_item<1> it) {
                auto grp = it.get_group();
                const int r = (int)it.get_group(0);
                const uint32_t lane = (uint32_t)it.get_local_id(0);
                const float* row_p = tile_max + (size_t)r * tiles;
                float lv[KLOC] = {-3.4e38f, -3.4e38f, -3.4e38f};
                uint32_t lt[KLOC] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
                for (uint32_t t = lane; t < (uint32_t)tiles; t += WG) {
                    const float v = row_p[t];
                    if (v > lv[2] || (v == lv[2] && t < lt[2])) {
                        if (v > lv[0] || (v == lv[0] && t < lt[0])) {
                            lv[2] = lv[1]; lt[2] = lt[1];
                            lv[1] = lv[0]; lt[1] = lt[0];
                            lv[0] = v; lt[0] = t;
                        } else if (v > lv[1] || (v == lv[1] && t < lt[1])) {
                            lv[2] = lv[1]; lt[2] = lt[1];
                            lv[1] = v; lt[1] = t;
                        } else {
                            lv[2] = v; lt[2] = t;
                        }
                    }
                }
#pragma unroll
                for (int s = 0; s < KLOC; ++s) {
                    cv[lane * KLOC + s] = lv[s];
                    ct[lane * KLOC + s] = lt[s];
                }
                sycl::group_barrier(grp);
                for (int k = 0; k < top_t; ++k) {
                    float bv = cv[lane * KLOC];
                    uint32_t bt = ct[lane * KLOC];
                    uint32_t bs = lane * KLOC;
#pragma unroll
                    for (int s = 1; s < KLOC; ++s) {
                        const float v = cv[lane * KLOC + s];
                        const uint32_t t = ct[lane * KLOC + s];
                        if (v > bv || (v == bv && t < bt)) {
                            bv = v;
                            bt = t;
                            bs = lane * KLOC + s;
                        }
                    }
                    rv[lane] = bv;
                    rt[lane] = bt;
                    rslot[lane] = bs;
                    sycl::group_barrier(grp);
                    for (uint32_t s = WG / 2; s > 0; s >>= 1) {
                        if (lane < s) {
                            const float ov = rv[lane + s];
                            const uint32_t ot = rt[lane + s];
                            if (ov > rv[lane] || (ov == rv[lane] && ot < rt[lane])) {
                                rv[lane] = ov;
                                rt[lane] = ot;
                                rslot[lane] = rslot[lane + s];
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                    if (lane == 0) {
                        top_tiles[(size_t)r * top_t + k] = rt[0];
                        cv[rslot[0]] = -3.4e38f;
                        ct[rslot[0]] = 0xFFFFFFFFu;
                    }
                    sycl::group_barrier(grp);
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_lm_head_rescore_argmax(rsycl_ctx* c, int type, const void* w_raw, const float* x, const uint32_t* top_tiles,
                                 float* part_vals, uint32_t* part_ids, uint32_t* out_pairs, int rows, int cols,
                                 int top_t, int tokens, const uint32_t* tables) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || top_t <= 0 || top_t > 64) return 2;
    if (type < 0 || type >= rd::N_TYPES || (cols % rd::block_vals(type)) != 0) return 2;
    switch (type) {
        case rd::F32:
            return launch_rescore_argmax<rd::F32>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                  top_t, tokens, tables);
        case rd::F16:
            return launch_rescore_argmax<rd::F16>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                  top_t, tokens, tables);
        case rd::BF16:
            return launch_rescore_argmax<rd::BF16>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        case rd::Q8_0:
            return launch_rescore_argmax<rd::Q8_0>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        case rd::Q4_K:
            return launch_rescore_argmax<rd::Q4_K>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        case rd::Q5_K:
            return launch_rescore_argmax<rd::Q5_K>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        case rd::Q6_K:
            return launch_rescore_argmax<rd::Q6_K>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        case rd::Q4_0:
            return launch_rescore_argmax<rd::Q4_0>(c, w_raw, x, top_tiles, part_vals, part_ids, out_pairs, rows, cols,
                                                   top_t, tokens, tables);
        default: return 2;
    }
}

int rsycl_lm_head_rescore_cands(rsycl_ctx* c, int type, const void* w_raw, const float* x, const uint32_t* top_tiles,
                                uint32_t* out_pairs, int rows, int cols, int top_t, int tokens,
                                const uint32_t* tables) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || top_t <= 0 || top_t > 64) return 2;
    if (type < 0 || type >= rd::N_TYPES || (cols % rd::block_vals(type)) != 0) return 2;
    switch (type) {
        case rd::F32:
            return launch_rescore_cands<rd::F32>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::F16:
            return launch_rescore_cands<rd::F16>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::BF16:
            return launch_rescore_cands<rd::BF16>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::Q8_0:
            return launch_rescore_cands<rd::Q8_0>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::Q4_K:
            return launch_rescore_cands<rd::Q4_K>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::Q5_K:
            return launch_rescore_cands<rd::Q5_K>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::Q6_K:
            return launch_rescore_cands<rd::Q6_K>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        case rd::Q4_0:
            return launch_rescore_cands<rd::Q4_0>(c, w_raw, x, top_tiles, out_pairs, rows, cols, top_t, tokens, tables);
        default: return 2;
    }
}

namespace {
class LmHeadW4DraftArgmaxK;
class LmHeadW4DraftArgmaxReduceK;
class LmHeadW4DraftTileMaxK;
class LmHeadW4DraftCandsK;
}  // namespace

int rsycl_lm_head_w4_draft_argmax(rsycl_ctx* c, const void* codes_v, const void* scales_v, const float* x,
                                  float* part_vals, uint32_t* part_ids, uint32_t* out_pairs, int rows, int cols,
                                  int draft_tiles, int special_tile0, int special_tiles) {
    if (rows <= 0 || cols <= 0 || (cols % kGroup) != 0) return 2;
    const int full_tiles = (rows + kW - 1) / kW;
    const int total_tiles = draft_tiles + special_tiles;
    if (draft_tiles < 0 || special_tiles < 0 || total_tiles <= 0 || draft_tiles > full_tiles) return 2;
    if (special_tiles > 0 && (special_tile0 < draft_tiles || special_tile0 + special_tiles > full_tiles)) return 2;
    const int groups = cols / kGroup;
    const auto* codes = static_cast<const uint8_t*>(codes_v);
    const auto* scales = static_cast<const sycl::half*>(scales_v);
    constexpr int kWg = 16;
    const size_t global_tiles = ((size_t)(total_tiles + kWg - 1) / kWg) * kWg;
    try {
        // Stage 1: per-tile W4G128 argmax (single pass, no Stage-3 Q6_K rescore).
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<LmHeadW4DraftArgmaxK>(
                sycl::nd_range<1>(global_tiles, kWg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int ti = (int)it.get_global_id(0);
                    if (ti >= total_tiles) return;
                    const int t = (ti < draft_tiles) ? ti : (special_tile0 + (ti - draft_tiles));
                    const int col0 = t * kW;
                    const uint8_t* t_codes = codes + (size_t)t * groups * kW4BlockBytes;
                    const sycl::half* t_scales = scales + (size_t)t * groups * kW;
                    esimd::simd<float, kW> acc(0.f);
                    for (int g = 0; g < groups; ++g) {
                        if (g + 1 < groups) {
                            const uint8_t* nb = t_codes + (size_t)(g + 1) * kW4BlockBytes;
#pragma unroll
                            for (int p = 0; p < kW4BlockBytes / 256; ++p) {
                                esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t*>(nb + p * 256),
                                                              kW4PastL2);
                            }
                        }
                        const float* xp = x + (size_t)g * kGroup;
                        esimd::simd<bf16, kGroup> a;
                        a.template select<64, 1>(0) = esimd::block_load<float, 64>(xp);
                        a.template select<64, 1>(64) = esimd::block_load<float, 64>(xp + 64);
                        const uint8_t* wp = t_codes + (size_t)g * kW4BlockBytes;
                        const esimd::simd<float, kW> sc =
                            esimd::block_load<sycl::half, kW>(t_scales + (size_t)g * kW);
                        w4_g128_accum<1>(acc, wp, a, sc);
                    }
                    const int valid = (col0 + kW <= rows) ? kW : (rows - col0);
                    float bv = -3.4e38f;
                    uint32_t bi = 0xFFFFFFFFu;
                    for (int l = 0; l < valid; ++l) {
                        const float v = (float)acc[l];
                        if (v > bv) {
                            bv = v;
                            bi = (uint32_t)(col0 + l);
                        }
                    }
                    part_vals[ti] = bv;
                    part_ids[ti] = bi;
                });
        }));
        // Stage 2: reduce `total_tiles` tile winners into a single `(id, val_bits)` pair.
        constexpr int SG = 16;
        constexpr int WG = 256;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(WG / SG), h);
            sycl::local_accessor<uint32_t, 1> si(sycl::range<1>(WG / SG), h);
            h.parallel_for<LmHeadW4DraftArgmaxReduceK>(
                sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const int lid = (int)it.get_local_id(0);
                    const int sub = lid / SG;
                    const int lane = lid % SG;
                    auto sg = it.get_sub_group();
                    float bv = -3.4e38f;
                    uint32_t bi = 0xFFFFFFFFu;
                    for (int ti = lid; ti < total_tiles; ti += WG) {
                        const float v = part_vals[ti];
                        const uint32_t id = part_ids[ti];
                        if (v > bv || (v == bv && id < bi)) {
                            bv = v;
                            bi = id;
                        }
                    }
#pragma unroll
                    for (uint32_t off = SG / 2; off > 0; off >>= 1) {
                        const float ov = sycl::shift_group_left(sg, bv, off);
                        const uint32_t oi = sycl::shift_group_left(sg, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0) {
                        sv[sub] = bv;
                        si[sub] = bi;
                    }
                    sycl::group_barrier(it.get_group());
                    if (sub == 0) {
                        bv = sv[lane];
                        bi = si[lane];
#pragma unroll
                        for (uint32_t off = SG / 2; off > 0; off >>= 1) {
                            const float ov = sycl::shift_group_left(sg, bv, off);
                            const uint32_t oi = sycl::shift_group_left(sg, bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (lane == 0) {
                            out_pairs[0] = bi;
                            out_pairs[1] = sycl::bit_cast<uint32_t>(bv);
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_lm_head_w4_draft_topk(rsycl_ctx* c, const void* codes_v, const void* scales_v, const float* x,
                                float* tile_max, uint32_t* top_tiles, uint32_t* out_pairs, int rows, int cols,
                                int draft_tiles, int special_tile0, int special_tiles, int top_t) {
    if (rows <= 0 || cols <= 0 || (cols % kGroup) != 0) return 2;
    const int full_tiles = (rows + kW - 1) / kW;
    const int total_tiles = draft_tiles + special_tiles;
    if (draft_tiles < 0 || special_tiles < 0 || total_tiles <= 0 || draft_tiles > full_tiles) return 2;
    if (special_tiles > 0 && (special_tile0 < draft_tiles || special_tile0 + special_tiles > full_tiles)) return 2;
    if (top_t <= 0 || top_t > 64 || top_t > total_tiles) return 2;
    const int groups = cols / kGroup;
    const auto* codes = static_cast<const uint8_t*>(codes_v);
    const auto* scales = static_cast<const sycl::half*>(scales_v);
    constexpr int kWg = 16;
    const size_t global_tiles = ((size_t)(total_tiles + kWg - 1) / kWg) * kWg;
    try {
        // Stage 1: per-tile W4G128 max over the draft tile subset.
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<LmHeadW4DraftTileMaxK>(
                sycl::nd_range<1>(global_tiles, kWg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int ti = (int)it.get_global_id(0);
                    if (ti >= total_tiles) return;
                    const int t = (ti < draft_tiles) ? ti : (special_tile0 + (ti - draft_tiles));
                    const int col0 = t * kW;
                    const uint8_t* t_codes = codes + (size_t)t * groups * kW4BlockBytes;
                    const sycl::half* t_scales = scales + (size_t)t * groups * kW;
                    esimd::simd<float, kW> acc(0.f);
                    for (int g = 0; g < groups; ++g) {
                        if (g + 1 < groups) {
                            const uint8_t* nb = t_codes + (size_t)(g + 1) * kW4BlockBytes;
#pragma unroll
                            for (int p = 0; p < kW4BlockBytes / 256; ++p) {
                                esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t*>(nb + p * 256),
                                                              kW4PastL2);
                            }
                        }
                        const float* xp = x + (size_t)g * kGroup;
                        esimd::simd<bf16, kGroup> a;
                        a.template select<64, 1>(0) = esimd::block_load<float, 64>(xp);
                        a.template select<64, 1>(64) = esimd::block_load<float, 64>(xp + 64);
                        const uint8_t* wp = t_codes + (size_t)g * kW4BlockBytes;
                        const esimd::simd<float, kW> sc =
                            esimd::block_load<sycl::half, kW>(t_scales + (size_t)g * kW);
                        w4_g128_accum<1>(acc, wp, a, sc);
                    }
                    const bool full_tile = (col0 + kW <= rows);
                    float mx;
                    if (full_tile) {
                        mx = esimd::hmax<float>(acc);
                    } else {
                        const int valid = rows - col0;
                        mx = -3.4e38f;
                        for (int l = 0; l < valid; ++l) {
                            const float v = (float)acc[l];
                            if (v > mx) mx = v;
                        }
                    }
                    tile_max[ti] = mx;
                });
        }));
        // Stage 2: top-`top_t` tile indices in `[0..total_tiles)`.
        const int rc = rsycl_lm_head_top_tiles(c, tile_max, top_tiles, total_tiles, top_t, 1);
        if (rc != 0) return rc;
        // Stage 3: emit W4G128 `(id, val_bits)` for the `top_t` winning tiles (hot in L1/L2, no Q6_K).
        const size_t cand_wg = 8;
        const size_t cand_global = ((size_t)(top_t + (int)cand_wg - 1) / cand_wg) * cand_wg;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<LmHeadW4DraftCandsK>(
                sycl::nd_range<1>(cand_global, cand_wg), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int idx = (int)it.get_global_id(0);
                    if (idx >= top_t) return;
                    const int ti = (int)top_tiles[idx];
                    const int t = (ti < draft_tiles) ? ti : (special_tile0 + (ti - draft_tiles));
                    const int col0 = t * kW;
                    const uint8_t* t_codes = codes + (size_t)t * groups * kW4BlockBytes;
                    const sycl::half* t_scales = scales + (size_t)t * groups * kW;
                    esimd::simd<float, kW> acc(0.f);
                    for (int g = 0; g < groups; ++g) {
                        const float* xp = x + (size_t)g * kGroup;
                        esimd::simd<bf16, kGroup> a;
                        a.template select<64, 1>(0) = esimd::block_load<float, 64>(xp);
                        a.template select<64, 1>(64) = esimd::block_load<float, 64>(xp + 64);
                        const uint8_t* wp = t_codes + (size_t)g * kW4BlockBytes;
                        const esimd::simd<float, kW> sc =
                            esimd::block_load<sycl::half, kW>(t_scales + (size_t)g * kW);
                        w4_g128_accum<1>(acc, wp, a, sc);
                    }
                    const int base = idx * kW;
                    for (int l = 0; l < kW; ++l) {
                        const int row = col0 + l;
                        const int out_off = 2 * (base + l);
                        if (row < rows) {
                            const float v = (float)acc[l];
                            out_pairs[out_off] = (uint32_t)row;
                            out_pairs[out_off + 1] = sycl::bit_cast<uint32_t>(v);
                        } else {
                            out_pairs[out_off] = 0xFFFFFFFFu;
                            out_pairs[out_off + 1] = sycl::bit_cast<uint32_t>(-3.4e38f);
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

#endif

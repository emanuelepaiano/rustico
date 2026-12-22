// ESIMD XMX/DPAS high-M prefill kernels for Intel Xe2 / Battlemage (Fase 3, S3.1).
// Compiled into `librsycl_xl.so` with `-doubleGRF` (256 GRF/thread) for zero register spilling.
//
// Only dispatched for `tokens > 8` (outside decode/speculative verification `1..=8`), keeping
// decode/verify bit-identity untouched while reusing the exact same load-time repacked weights
// (`RepackI8` VNNI and `MoeW4Layout` blobs) with zero extra VRAM.
#include "rsycl.h"

#ifdef RSYCL_STUB

int rsycl_dpas_i8_prefill(rsycl_ctx*, const int8_t*, const float*, const float*, float*, int, int, int) { return 3; }
int rsycl_hc_down_dpas_prefill(rsycl_ctx*, const int8_t*, const float*, const float*, float*, float*, int, int, int,
                               int, int) {
    return 3;
}
int rsycl_hc_up_mix_dpas_prefill(rsycl_ctx*, const int8_t*, const float*, const float*, const float*, float*, int, int,
                                 int, int) {
    return 3;
}
int rsycl_swiglu_split(rsycl_ctx*, const float*, float*, int, int) { return 3; }
int rsycl_qsa_union(rsycl_ctx*, const uint32_t*, const uint32_t*, uint32_t*, int, int, int, int, int) { return 3; }
int rsycl_qsa_scores_prefill(rsycl_ctx*, const float*, const float*, float*, int, int, int, int, int, int) { return 3; }
int rsycl_qsa_attend_sparse_prefill(rsycl_ctx*, const float*, const float*, const float*, const uint32_t*,
                                    const float*, float*, int, int, int, int, int, int, int) {
    return 3;
}
int rsycl_moe_route_prefill(rsycl_ctx*, const float*, const float*, const float*, float*, float*, uint32_t*, uint32_t*,
                            uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, int, int, int, int) {
    return 3;
}
int rsycl_moe_dpas_gu_prefill(rsycl_ctx*, const float*, const void*, const uint32_t*, const uint32_t*, const uint32_t*,
                              void*, int, int, int, int, int, size_t, size_t, size_t) {
    return 3;
}
int rsycl_moe_dpas_dn_prefill(rsycl_ctx*, const void*, const void*, const uint32_t*, const uint32_t*, float*, int, int,
                              int, int, size_t, size_t, size_t) {
    return 3;
}
int rsycl_qsa_attend_dense_prefill(rsycl_ctx*, const float*, const float*, const float*, const float*, float*, int, int,
                                   int, int, int) {
    return 3;
}
int rsycl_dn_delta_norm_gate_prefill(rsycl_ctx*, const float*, const float*, const float*, const float*, const float*,
                                     const float*, float*, float*, int, int, int, int, int, int, int, float) {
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
constexpr int kCallElems = kW * kKCall;              // 256
constexpr int kGroup = 128;
constexpr int kCalls = kGroup / kKCall;              // 8
constexpr int kGroupElems = kCalls * kCallElems;     // 2048
constexpr int kW4BlockBytes = kGroup * kW / 2;       // 1024
constexpr int kW4CallBytes = kW4BlockBytes / kCalls;  // 128
constexpr int kMoeBlockRows = 16;                    // 2 threads x 8 rows per MoE prefill WG (low idle at n=256..512)

constexpr auto kW4PastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};
constexpr auto kW4Stream = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

class F32ToBf16K;

// Convert `n` contiguous floats into `c->x_bf16` (4 KiB-aligned) so XMX prefill kernels can use
// Xe2 hardware `esimd::load_2d<uint16_t, 16, MB>` (2x less activation traffic, 1 instruction/tile).
int ensure_x_bf16(rsycl_ctx* c, const float* src, size_t n) {
    try {
        if (c->x_bf16_cap < n) {
            c->q.wait();
            if (c->x_bf16) sycl::free(c->x_bf16, c->q);
            const size_t cap = ((n + 4095) / 4096) * 4096;
            c->x_bf16 = static_cast<uint16_t*>(sycl::aligned_alloc_device(4096, cap * sizeof(uint16_t), c->q));
            if (!c->x_bf16) {
                c->x_bf16_cap = 0;
                return 1;
            }
            c->x_bf16_cap = cap;
        }
        uint16_t* dst = c->x_bf16;
        constexpr size_t kChunk = 64;
        const size_t chunks = (n + kChunk - 1) / kChunk;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<F32ToBf16K>(
                sycl::nd_range<1>(chunks, 1),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const size_t base = it.get_group(0) * kChunk;
                    if (base + kChunk <= n) {
                        const esimd::simd<float, kChunk> vf = esimd::block_load<float, kChunk>(src + base);
                        esimd::simd<bf16, kChunk> vb = vf;
                        const esimd::simd<uint16_t, kChunk> vu = vb.template bit_cast_view<uint16_t>();
                        esimd::block_store<uint16_t, kChunk>(dst + base, vu);
                    } else {
                        for (size_t i = base; i < n; ++i) {
                            const bf16 b(src[i]);
                            dst[i] = sycl::bit_cast<uint16_t>(b);
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ---- 1. Dense `RepackI8` SLM-tiled XMX/DPAS prefill GEMM (`load_2d` + `MB = 16` / `8`) ------------

template <int MB, int NT, int WG>
class DpasI8PrefillK;

template <int MB, int NT, int WG>
int launch_dpas_i8_pf(rsycl_ctx* c, const int8_t* w, const float* scale, const uint16_t* a16, float* y, int rows,
                      int cols, int tokens) {
    static_assert(MB == 8 || MB == 16, "MB must be 8 or 16");
    constexpr int kSlmBytes = 2 * NT * kCalls * kCallElems * 2;
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    const int tail_calls = (cols % kGroup) / kKCall;
    const int total_groups = groups + (tail_calls > 0 ? 1 : 0);
    const int rgs = (tokens + WG * MB - 1) / (WG * MB);
    const int cbs = (tiles + NT - 1) / NT;
    const size_t wgs = (size_t)rgs * (size_t)cbs;
    const bool col_fastest = (cbs <= rgs);
    const unsigned sw = (unsigned)(cols * 2 - 1);
    const unsigned sh = (unsigned)(tokens - 1);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<DpasI8PrefillK<MB, NT, WG>>(
                sycl::nd_range<1>(wgs * WG, WG),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<kSlmBytes>();
                    const int gid = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    const int rb = col_fastest ? (gid / cbs) : (gid % rgs);
                    const int cb = col_fastest ? (gid % cbs) : (gid / rgs);
                    const int m0 = (rb * WG + lid) * MB;

                    esimd::simd<float, NT * MB * kW> acc(0.f);

                    for (int g = 0; g < total_groups; ++g) {
                        const int buf = g & 1;
                        const bool is_tail = (g >= groups);
                        const int calls = is_tail ? tail_calls : kCalls;
                        for (int u = lid; u < NT * kCalls; u += WG) {
                            const int t = u / kCalls;
                            const int j = u % kCalls;
                            const int tt = cb * NT + t;
                            if (tt >= tiles || j >= calls) continue;
                            const int8_t* src =
                                is_tail
                                    ? (w + (size_t)groups * tiles * kGroupElems +
                                       (size_t)tt * tail_calls * kCallElems + (size_t)j * kCallElems)
                                    : (w + ((size_t)g * tiles + tt) * kGroupElems + (size_t)j * kCallElems);
                            const esimd::simd<int8_t, kCallElems> raw = esimd::block_load<int8_t, kCallElems>(src);
                            const esimd::simd<float, kCallElems> wf = raw;
                            const esimd::simd<bf16, kCallElems> wb = wf;
                            const uint32_t off = (uint32_t)(((buf * NT + t) * kCalls + j) * kCallElems * 2);
                            esimd::slm_block_store<bf16, kCallElems>(off, wb);
                        }
                        esimd::barrier();

                        if (m0 < tokens) {
                            for (int j = 0; j < calls; ++j) {
                                const int k0 = g * kGroup + j * kKCall;
                                esimd::simd<uint16_t, MB * kKCall> au =
                                    esimd::load_2d<uint16_t, kKCall, MB>(a16, sw, sh, sw, k0, m0);
                                esimd::simd<bf16, MB * kKCall> av = au.template bit_cast_view<bf16>();
#pragma unroll
                                for (int t = 0; t < NT; ++t) {
                                    const uint32_t off = (uint32_t)(((buf * NT + t) * kCalls + j) * kCallElems * 2);
                                    const esimd::simd<bf16, kCallElems> b = esimd::slm_block_load<bf16, kCallElems>(off);
#pragma unroll
                                    for (int r = 0; r < MB / 8; ++r) {
                                        auto cv = acc.template select<128, 1>((t * MB + r * 8) * kW);
                                        esimd::simd<float, 128> c_in = cv;
                                        const esimd::simd<bf16, 128> ar = av.template select<128, 1>(r * 128);
                                        cv = xmx::dpas<8, 8, float, float, bf16, bf16>(c_in, b, ar);
                                    }
                                }
                            }
                        }
                    }

                    if (m0 >= tokens) return;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int tt = cb * NT + t;
                        if (tt >= tiles) continue;
                        const int col0 = tt * kW;
                        const bool full_tile = (col0 + kW <= rows);
                        const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + col0);
#pragma unroll
                        for (int r = 0; r < MB; ++r) {
                            const int row = m0 + r;
                            if (row >= tokens) break;
                            const esimd::simd<float, kW> out =
                                acc.template select<kW, 1>((t * MB + r) * kW) * sc;
                            float* yp = y + (size_t)row * rows + col0;
                            if (full_tile) {
                                out.copy_to(yp);
                            } else {
                                for (int l = 0; l < rows - col0; ++l) yp[l] = out[l];
                            }
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ---- 2. Fused HC down+SiLU+inject prefill (`NT = 4` + `load_2d` bf16 = 6.8x less `xn` traffic) ----

class HcDownDpasPrefillK;

int launch_hc_down_pf(rsycl_ctx* c, const int8_t* w, const float* scale, const uint16_t* a16, float* lo2,
                      float* inj_out, int rows, int cols, int low_rank, int count, int tokens) {
    constexpr int MB = 8;
    constexpr int NT = 2;  // 32 cols/WG -> 16 KB SLM (2x WG residency) + 9 col-blocks
    constexpr int WG = 8;  // 64 rows/WG -> 4x thread occupancy per Xe-core vs (NT=4, WG=4)
    constexpr int kSlmBytes = 2 * NT * kCalls * kCallElems * 2;  // 16 KB double-buffered
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    const int tail_calls = (cols % kGroup) / kKCall;
    const int total_groups = groups + (tail_calls > 0 ? 1 : 0);
    const int rgs = (tokens + WG * MB - 1) / (WG * MB);
    const int cbs = (tiles + NT - 1) / NT;
    const size_t wgs = (size_t)rgs * (size_t)cbs;
    const float inv_count = 1.f / (float)count;
    const unsigned sw = (unsigned)(cols * 2 - 1);
    const unsigned sh = (unsigned)(tokens - 1);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<HcDownDpasPrefillK>(
                sycl::nd_range<1>(wgs * WG, WG),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<kSlmBytes>();
                    const int gid = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    // Column-fastest so all 5 col-blocks of a row-block share L2-resident `xn` bf16.
                    const int rb = gid / cbs;
                    const int cb = gid % cbs;
                    const int m0 = (rb * WG + lid) * MB;

                    esimd::simd<float, NT * MB * kW> acc(0.f);
                    for (int g = 0; g < total_groups; ++g) {
                        const int buf = g & 1;
                        const bool is_tail = (g >= groups);
                        const int calls = is_tail ? tail_calls : kCalls;
                        for (int u = lid; u < NT * kCalls; u += WG) {
                            const int t = u / kCalls;
                            const int j = u % kCalls;
                            const int tt = cb * NT + t;
                            if (tt >= tiles || j >= calls) continue;
                            const int8_t* src =
                                is_tail
                                    ? (w + (size_t)groups * tiles * kGroupElems +
                                       (size_t)tt * tail_calls * kCallElems + (size_t)j * kCallElems)
                                    : (w + ((size_t)g * tiles + tt) * kGroupElems + (size_t)j * kCallElems);
                            const esimd::simd<int8_t, kCallElems> raw = esimd::block_load<int8_t, kCallElems>(src);
                            const esimd::simd<float, kCallElems> wf = raw;
                            const esimd::simd<bf16, kCallElems> wb = wf;
                            esimd::slm_block_store<bf16, kCallElems>(
                                (uint32_t)(((buf * NT + t) * kCalls + j) * kCallElems * 2), wb);
                        }
                        esimd::barrier();
                        if (m0 < tokens) {
                            for (int j = 0; j < calls; ++j) {
                                const int k0 = g * kGroup + j * kKCall;
                                esimd::simd<uint16_t, MB * kKCall> au =
                                    esimd::load_2d<uint16_t, kKCall, MB>(a16, sw, sh, sw, k0, m0);
                                const esimd::simd<bf16, MB * kKCall> ar = au.template bit_cast_view<bf16>();
#pragma unroll
                                for (int t = 0; t < NT; ++t) {
                                    const esimd::simd<bf16, kCallElems> b = esimd::slm_block_load<bf16, kCallElems>(
                                        (uint32_t)(((buf * NT + t) * kCalls + j) * kCallElems * 2));
                                    auto cv = acc.template select<MB * kW, 1>(t * MB * kW);
                                    esimd::simd<float, MB * kW> c_in = cv;
                                    cv = xmx::dpas<8, MB, float, float, bf16, bf16>(c_in, b, ar);
                                }
                            }
                        }
                    }

                    if (m0 >= tokens) return;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int tt = cb * NT + t;
                        if (tt >= tiles) continue;
                        const int col0 = tt * kW;
                        const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + col0);
#pragma unroll
                        for (int r = 0; r < MB; ++r) {
                            const int row = m0 + r;
                            if (row >= tokens) break;
                            const esimd::simd<float, kW> v =
                                (acc.template select<kW, 1>((t * MB + r) * kW) * sc) * inv_count;
                            const esimd::simd<float, kW> sv = v / (1.f + esimd::exp(-v));
                            if (col0 + kW <= low_rank) {
                                sv.copy_to(lo2 + (size_t)row * low_rank + col0);
                            } else {
                                const int rem = rows - col0;
                                for (int l = 0; l < kW && l < rem; ++l) {
                                    const int cidx = col0 + l;
                                    if (cidx < low_rank) {
                                        lo2[(size_t)row * low_rank + cidx] = sv[l];
                                    } else if (inj_out) {
                                        inj_out[(size_t)row * count + (cidx - low_rank)] = v[l];
                                    }
                                }
                            }
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ---- 3. Fused HC up+sigmoid+mix prefill (`MB = 16`, `load_2d` bf16) -------------------------------

class HcUpMixDpasPrefillK;

int launch_hc_up_mix_pf(rsycl_ctx* c, const int8_t* w, const float* scale, const uint16_t* lo2_16, const float* xn,
                        float* y, int ne, int count, int low_rank, int tokens) {
    constexpr int MB = 16;
    constexpr int WG = 8;  // 128 rows/WG -> 512 WGs x 8T = 4096 threads for 512 tokens x 128 tiles
    constexpr int kSlmBytes = 2 * kCalls * kCallElems * 2;  // 8 KB double-buffered
    const int tiles_ne = ne / kW;
    const int total_tiles = count * tiles_ne;
    const int groups = low_rank / kGroup;
    const int rgs = (tokens + WG * MB - 1) / (WG * MB);
    const size_t wgs = (size_t)rgs * (size_t)tiles_ne;
    const size_t width = (size_t)count * (size_t)ne;
    const float inv_count = 1.f / (float)count;
    const unsigned sw = (unsigned)(low_rank * 2 - 1);
    const unsigned sh = (unsigned)(tokens - 1);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<HcUpMixDpasPrefillK>(
                sycl::nd_range<1>(wgs * WG, WG),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<kSlmBytes>();
                    const int gid = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    const int rb = gid % rgs;
                    const int j = gid / rgs;
                    const int col0 = j * kW;
                    const int m0 = (rb * WG + lid) * MB;

                    esimd::simd<float, MB * kW> sum(0.f);
                    int step = 0;
                    for (int s = 0; s < count; ++s) {
                        const int tt = s * tiles_ne + j;
                        esimd::simd<float, MB * kW> acc(0.f);
                        for (int g = 0; g < groups; ++g, ++step) {
                            const int buf = step & 1;
                            const int8_t* src =
                                w + ((size_t)g * total_tiles + tt) * kGroupElems + (size_t)lid * kCallElems;
                            const esimd::simd<int8_t, kCallElems> raw = esimd::block_load<int8_t, kCallElems>(src);
                            const esimd::simd<float, kCallElems> wf = raw;
                            const esimd::simd<bf16, kCallElems> wb = wf;
                            esimd::slm_block_store<bf16, kCallElems>(
                                (uint32_t)((buf * kCalls + lid) * kCallElems * 2), wb);
                            esimd::barrier();

                            if (m0 < tokens) {
#pragma unroll
                                for (int jj = 0; jj < kCalls; ++jj) {
                                    const int k0 = g * kGroup + jj * kKCall;
                                    esimd::simd<uint16_t, MB * kKCall> au =
                                        esimd::load_2d<uint16_t, kKCall, MB>(lo2_16, sw, sh, sw, k0, m0);
                                    esimd::simd<bf16, MB * kKCall> av = au.template bit_cast_view<bf16>();
                                    const esimd::simd<bf16, kCallElems> b = esimd::slm_block_load<bf16, kCallElems>(
                                        (uint32_t)((buf * kCalls + jj) * kCallElems * 2));
#pragma unroll
                                    for (int r = 0; r < 2; ++r) {
                                        auto cv = acc.template select<128, 1>(r * 128);
                                        esimd::simd<float, 128> c_in = cv;
                                        const esimd::simd<bf16, 128> ar = av.template select<128, 1>(r * 128);
                                        cv = xmx::dpas<8, 8, float, float, bf16, bf16>(c_in, b, ar);
                                    }
                                }
                            }
                        }
                        if (m0 < tokens) {
                            const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + (size_t)tt * kW);
#pragma unroll
                            for (int r = 0; r < MB; ++r) {
                                const int row = m0 + r;
                                if (row >= tokens) break;
                                const esimd::simd<float, kW> gate = acc.template select<kW, 1>(r * kW) * sc;
                                const esimd::simd<float, kW> xr =
                                    esimd::block_load<float, kW>(xn + (size_t)row * width + (size_t)s * ne + col0);
                                sum.template select<kW, 1>(r * kW) += xr * (1.f / (1.f + esimd::exp(-gate)));
                            }
                        }
                    }

                    if (m0 >= tokens) return;
#pragma unroll
                    for (int r = 0; r < MB; ++r) {
                        const int row = m0 + r;
                        if (row >= tokens) break;
                        const esimd::simd<float, kW> out = sum.template select<kW, 1>(r * kW) * inv_count;
                        out.copy_to(y + (size_t)row * ne + col0);
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ---- 4. MoE Prefill W4G128/W4G32 zero-SLM zero-barrier ESIMD kernels (16-row segments) ------------
// Matches Xenithium's `moe_rows_gu.cpp` pattern: 1 work-item per `(segment, tile)` for `gate+up`
// and 2 tiles per work-item for `down`, packed 4 items/WG (`nd_range<1>(..., 4)`) so adjacent tiles
// of the same segment share L1 hits on `x_bf16`/`h_bf16` with ZERO SLM and ZERO barriers.

inline esimd::simd<uint8_t, kW4BlockBytes> w4_load_stream(const uint8_t* wp) SYCL_ESIMD_FUNCTION {
    esimd::simd<uint8_t, kW4BlockBytes> raw;
    raw.template select<512, 1>(0) = esimd::block_load<uint8_t, 512>(wp, kW4Stream);
    raw.template select<512, 1>(512) = esimd::block_load<uint8_t, 512>(wp + 512, kW4Stream);
    return raw;
}

inline esimd::simd<bf16, kCallElems> w4_decode_call(esimd::simd<uint8_t, kW4BlockBytes>& raw,
                                                    int j) SYCL_ESIMD_FUNCTION {
    const esimd::simd<uint8_t, kW4CallBytes> bytes = raw.template select<kW4CallBytes, 1>(j * kW4CallBytes);
    const esimd::simd<int16_t, kW4CallBytes> lo = esimd::simd<int16_t, kW4CallBytes>(bytes & 15) - 8;
    const esimd::simd<int16_t, kW4CallBytes> hi = esimd::simd<int16_t, kW4CallBytes>(bytes >> 4) - 8;
    esimd::simd<bf16, kCallElems> b;
    b.template select<kW4CallBytes, 2>(0) = esimd::simd<float, kW4CallBytes>(lo);
    b.template select<kW4CallBytes, 2>(1) = esimd::simd<float, kW4CallBytes>(hi);
    return b;
}

template <bool G32>
inline void w4_reg_accum_pair(esimd::simd<float, 8 * kW>& a0, esimd::simd<float, 8 * kW>& a1,
                              esimd::simd<uint8_t, kW4BlockBytes>& raw, const sycl::half* scales_grp, int total_rows,
                              int col0, esimd::simd<bf16, 8 * kGroup>& x0, esimd::simd<bf16, 8 * kGroup>& x1,
                              bool two) SYCL_ESIMD_FUNCTION {
    if constexpr (!G32) {
        esimd::simd<float, 8 * kW> g0(0.f), g1(0.f);
#pragma unroll
        for (int j = 0; j < kCalls; ++j) {
            const esimd::simd<bf16, kCallElems> b = w4_decode_call(raw, j);
            esimd::simd<bf16, 8 * kKCall> at;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                at.template select<kKCall, 1>(r * kKCall) = x0.template select<kKCall, 1>(r * kGroup + j * kKCall);
            }
            g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b, at);
            if (two) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    at.template select<kKCall, 1>(r * kKCall) = x1.template select<kKCall, 1>(r * kGroup + j * kKCall);
                }
                g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b, at);
            }
        }
        const esimd::simd<float, kW> sc = esimd::block_load<sycl::half, kW>(scales_grp + col0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            a0.template select<kW, 1>(r * kW) += g0.template select<kW, 1>(r * kW) * sc;
        }
        if (two) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                a1.template select<kW, 1>(r * kW) += g1.template select<kW, 1>(r * kW) * sc;
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            esimd::simd<float, 8 * kW> g0(0.f), g1(0.f);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = 2 * s + jj;
                const esimd::simd<bf16, kCallElems> b = w4_decode_call(raw, j);
                esimd::simd<bf16, 8 * kKCall> at;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    at.template select<kKCall, 1>(r * kKCall) = x0.template select<kKCall, 1>(r * kGroup + j * kKCall);
                }
                g0 = xmx::dpas<8, 8, float, float, bf16, bf16>(g0, b, at);
                if (two) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        at.template select<kKCall, 1>(r * kKCall) =
                            x1.template select<kKCall, 1>(r * kGroup + j * kKCall);
                    }
                    g1 = xmx::dpas<8, 8, float, float, bf16, bf16>(g1, b, at);
                }
            }
            const esimd::simd<float, kW> sc =
                esimd::block_load<sycl::half, kW>(scales_grp + (size_t)s * total_rows + col0);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                a0.template select<kW, 1>(r * kW) += g0.template select<kW, 1>(r * kW) * sc;
            }
            if (two) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    a1.template select<kW, 1>(r * kW) += g1.template select<kW, 1>(r * kW) * sc;
                }
            }
        }
    }
}

template <bool G32>
class MoeDpasGuPrefillK;

template <bool G32>
int launch_moe_gu_pf(rsycl_ctx* c, const uint16_t* x_bf16, const uint8_t* blobs, const uint32_t* work_buf,
                     const uint32_t* sorted_tok, const uint32_t* sorted_slot, uint16_t* h_bf16_out, int max_works,
                     int H, int I, size_t expert_stride, size_t gu_codes_off, size_t gu_scales_off) {
    constexpr int kWg = 4;
    const int tiles_i = I / kW;
    const int total_tiles = 2 * tiles_i;
    const int total_rows = 2 * I;
    const int G = H / kGroup;
    const int s_per_g = G32 ? 4 : 1;
    const size_t items = (size_t)max_works * (size_t)tiles_i;
    const size_t global_items = ((items + kWg - 1) / kWg) * kWg;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<MoeDpasGuPrefillK<G32>>(
                sycl::nd_range<1>(global_items, kWg),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int gid = (int)it.get_global_id(0);
                    const int w_idx = gid / tiles_i;
                    const int j = gid % tiles_i;
                    if (w_idx >= (int)work_buf[0]) return;

                    const int e = (int)work_buf[1 + 3 * w_idx];
                    const int start = (int)work_buf[1 + 3 * w_idx + 1];
                    const int cnt = (int)work_buf[1 + 3 * w_idx + 2];
                    const bool two = (cnt > 8);

                    int toks[16], slots[16];
                    for (int r = 0; r < cnt; ++r) {
                        toks[r] = (int)sorted_tok[start + r];
                        slots[r] = (int)sorted_slot[start + r];
                    }
                    for (int r = cnt; r < 16; ++r) {
                        toks[r] = toks[cnt - 1];
                        slots[r] = slots[cnt - 1];
                    }

                    const uint8_t* blob = blobs + (size_t)e * expert_stride;
                    const uint8_t* codes = blob + gu_codes_off;
                    const sycl::half* scales = reinterpret_cast<const sycl::half*>(blob + gu_scales_off);

                    esimd::simd<float, 8 * kW> ga0(0.f), ga1(0.f), ua0(0.f), ua1(0.f);
                    for (int g = 0; g < G; ++g) {
                        esimd::simd<bf16, 8 * kGroup> ah0, ah1;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<uint16_t, kGroup> xr = esimd::block_load<uint16_t, kGroup>(
                                x_bf16 + (size_t)toks[r] * H + (size_t)g * kGroup);
                            ah0.template select<kGroup, 1>(r * kGroup) = xr.template bit_cast_view<bf16>();
                        }
                        if (two) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                esimd::simd<uint16_t, kGroup> xr = esimd::block_load<uint16_t, kGroup>(
                                    x_bf16 + (size_t)toks[8 + r] * H + (size_t)g * kGroup);
                                ah1.template select<kGroup, 1>(r * kGroup) = xr.template bit_cast_view<bf16>();
                            }
                        }
                        const sycl::half* sg = scales + (size_t)g * s_per_g * total_rows;
                        const size_t gbase = (size_t)g * total_tiles;
                        auto rg = w4_load_stream(codes + (gbase + j) * kW4BlockBytes);
                        auto ru = w4_load_stream(codes + (gbase + tiles_i + j) * kW4BlockBytes);
                        w4_reg_accum_pair<G32>(ga0, ga1, rg, sg, total_rows, j * kW, ah0, ah1, two);
                        w4_reg_accum_pair<G32>(ua0, ua1, ru, sg, total_rows, (tiles_i + j) * kW, ah0, ah1, two);
                    }

                    const int n0 = std::min(8, cnt);
                    for (int r = 0; r < n0; ++r) {
                        const esimd::simd<float, kW> gv = ga0.template select<kW, 1>(r * kW);
                        const esimd::simd<float, kW> uv = ua0.template select<kW, 1>(r * kW);
                        esimd::simd<bf16, kW> out = (gv / (1.f + esimd::exp(-gv))) * uv;
                        esimd::simd<uint16_t, kW> u = out.template bit_cast_view<uint16_t>();
                        u.copy_to(h_bf16_out + (size_t)slots[r] * I + j * kW);
                    }
                    if (two) {
                        for (int r = 0; r < cnt - 8; ++r) {
                            const esimd::simd<float, kW> gv = ga1.template select<kW, 1>(r * kW);
                            const esimd::simd<float, kW> uv = ua1.template select<kW, 1>(r * kW);
                            esimd::simd<bf16, kW> out = (gv / (1.f + esimd::exp(-gv))) * uv;
                            esimd::simd<uint16_t, kW> u = out.template bit_cast_view<uint16_t>();
                            u.copy_to(h_bf16_out + (size_t)slots[8 + r] * I + j * kW);
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <bool G32>
class MoeDpasDnPrefillK;

template <bool G32>
int launch_moe_dn_pf(rsycl_ctx* c, const uint16_t* h_bf16_in, const uint8_t* blobs, const uint32_t* work_buf,
                     const uint32_t* sorted_slot, float* out_buf, int max_works, int H, int I, size_t expert_stride,
                     size_t dn_codes_off, size_t dn_scales_off) {
    constexpr int kWg = 4;
    const int tiles_h = H / kW;
    const int tile_pairs = (tiles_h + 1) / 2;  // 2 output tiles (32 cols) per item
    const int G = I / kGroup;
    const int s_per_g = G32 ? 4 : 1;
    const size_t items = (size_t)max_works * (size_t)tile_pairs;
    const size_t global_items = ((items + kWg - 1) / kWg) * kWg;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<MoeDpasDnPrefillK<G32>>(
                sycl::nd_range<1>(global_items, kWg),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    const int gid = (int)it.get_global_id(0);
                    const int w_idx = gid / tile_pairs;
                    const int tp = gid % tile_pairs;
                    if (w_idx >= (int)work_buf[0]) return;

                    const int j0 = tp * 2;
                    const int j1 = j0 + 1;
                    const bool has1 = (j1 < tiles_h);

                    const int e = (int)work_buf[1 + 3 * w_idx];
                    const int start = (int)work_buf[1 + 3 * w_idx + 1];
                    const int cnt = (int)work_buf[1 + 3 * w_idx + 2];
                    const bool two = (cnt > 8);

                    int slots[16];
                    for (int r = 0; r < cnt; ++r) slots[r] = (int)sorted_slot[start + r];
                    for (int r = cnt; r < 16; ++r) slots[r] = slots[cnt - 1];

                    const uint8_t* blob = blobs + (size_t)e * expert_stride;
                    const uint8_t* codes = blob + dn_codes_off;
                    const sycl::half* scales = reinterpret_cast<const sycl::half*>(blob + dn_scales_off);

                    esimd::simd<float, 8 * kW> a00(0.f), a01(0.f), a10(0.f), a11(0.f);
                    for (int g = 0; g < G; ++g) {
                        esimd::simd<bf16, 8 * kGroup> ah0, ah1;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<uint16_t, kGroup> hr = esimd::block_load<uint16_t, kGroup>(
                                h_bf16_in + (size_t)slots[r] * I + (size_t)g * kGroup);
                            ah0.template select<kGroup, 1>(r * kGroup) = hr.template bit_cast_view<bf16>();
                        }
                        if (two) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                esimd::simd<uint16_t, kGroup> hr = esimd::block_load<uint16_t, kGroup>(
                                    h_bf16_in + (size_t)slots[8 + r] * I + (size_t)g * kGroup);
                                ah1.template select<kGroup, 1>(r * kGroup) = hr.template bit_cast_view<bf16>();
                            }
                        }
                        const sycl::half* sg = scales + (size_t)g * s_per_g * H;
                        const size_t gbase = (size_t)g * tiles_h;
                        auto r0 = w4_load_stream(codes + (gbase + j0) * kW4BlockBytes);
                        w4_reg_accum_pair<G32>(a00, a01, r0, sg, H, j0 * kW, ah0, ah1, two);
                        if (has1) {
                            auto r1 = w4_load_stream(codes + (gbase + j1) * kW4BlockBytes);
                            w4_reg_accum_pair<G32>(a10, a11, r1, sg, H, j1 * kW, ah0, ah1, two);
                        }
                    }

                    const int n0 = std::min(8, cnt);
                    for (int r = 0; r < n0; ++r) {
                        const size_t base = (size_t)slots[r] * H;
                        const esimd::simd<float, kW> v0 = a00.template select<kW, 1>(r * kW);
                        v0.copy_to(out_buf + base + j0 * kW);
                        if (has1) {
                            const esimd::simd<float, kW> v1 = a10.template select<kW, 1>(r * kW);
                            v1.copy_to(out_buf + base + j1 * kW);
                        }
                    }
                    if (two) {
                        for (int r = 0; r < cnt - 8; ++r) {
                            const size_t base = (size_t)slots[8 + r] * H;
                            const esimd::simd<float, kW> v0 = a01.template select<kW, 1>(r * kW);
                            v0.copy_to(out_buf + base + j0 * kW);
                            if (has1) {
                                const esimd::simd<float, kW> v1 = a11.template select<kW, 1>(r * kW);
                                v1.copy_to(out_buf + base + j1 * kW);
                            }
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// ---- 5. QSA Dense Causal Flash-Attention ESIMD XMX (`hd == 256`, `g <= 8`, `n > 8`) ---------------
// Each WG = `(kv_head, q_block of 8 tokens)` with `WG = 8` threads (1 thread per query head `h` of
// the KV group; idle for `h >= g`, still helps stage K/V into SLM). Both `QK^T` and `PV` run on
// `xmx::dpas<8, 8>` bf16 with online softmax and fused `sigmoid(gate)`, zero partials, zero combine.

//
// `Sparse`: the 8 tokens of a block walk the union of the KV blocks they selected (`rsycl_qsa_union`:
// `kv block << 8 | mask of the tokens that chose it`, ascending), so each K/V row is read once for the
// 8 of them; a token's scores on blocks it did not choose are masked like the future positions.
template <bool Sparse>
class QsaFlashXmxK;
class QsaUnionK;
class QsaScoresPfK;

template <bool Sparse>
int launch_qsa_flash_xmx(rsycl_ctx* c, const float* q, const float* kc, const float* vc, const float* gate, float* o,
                         int n_head, int n_kv, int hd, int n, int dense_pos0, const uint32_t* un, int un_stride,
                         int kpool) {
    if (hd != 256) return 2;
    if (Sparse && (kpool <= 0 || 16 % kpool != 0)) return 2;
    const int g = n_head / n_kv;
    if (g <= 0 || g > 8) return 2;
    constexpr int kWG = 8;
    constexpr int kMQ = 8;
    constexpr int kBK = 16;
    constexpr int kD = 256;
    constexpr int kDTiles = kD / 16;             // 16
    constexpr uint32_t kKVSlm = kDTiles * 512;   // 8192 B (16 tiles * 256 bf16 * 2 B)
    const int q_blocks = (n + kMQ - 1) / kMQ;
    const size_t kv_stride = (size_t)n_kv * (size_t)kD;
    const float scale = 1.f / std::sqrt((float)kD);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<QsaFlashXmxK<Sparse>>(
                sycl::nd_range<2>({(size_t)q_blocks, (size_t)n_kv * kWG}, {1, (size_t)kWG}),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    // SLM: 8 KB K_vnni + 8 KB V_vnni = 16 KB total.
                    esimd::slm_init<2 * kKVSlm>();
                    const int qb = (int)it.get_group(0);
                    const int kvh = (int)it.get_group(1);
                    const int lid = (int)it.get_local_id(1);
                    const int q0 = qb * kMQ;
                    const int qm = std::min(kMQ, n - q0);
                    const int max_kv = dense_pos0 + q0 + qm;  // exclusive upper bound of visible KV positions
                    const bool active_h = (lid < g);
                    const int head = kvh * g + lid;
                    const size_t kv_col = (size_t)kvh * kD;

                    // Preload this head's 8 query rows (8 x 256 bf16 = 4 KB = 64 GRF) scaled by 1/sqrt(hd).
                    esimd::simd<bf16, kMQ * kD> q_reg;
                    if (active_h) {
                        for (int r = 0; r < kMQ; ++r) {
                            const int qr = (r < qm) ? (q0 + r) : (q0 + qm - 1);
                            const float* qp = q + ((size_t)qr * n_head + head) * kD;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const esimd::simd<float, 64> vf = esimd::block_load<float, 64>(qp + p * 64) * scale;
                                q_reg.template select<64, 1>(r * kD + p * 64) = vf;
                            }
                        }
                    }

                    // Running online softmax state + output accumulator (8 x 256 f32 = 128 GRF).
                    esimd::simd<float, kMQ> m_run(-1e30f);
                    esimd::simd<float, kMQ> l_run(0.f);
                    esimd::simd<float, kMQ * kD> o_acc(0.f);

                    // Sparse: `un[0]` blocks of `kpool` cells; the walk is over their cells in order.
                    const uint32_t* ul = Sparse ? un + (size_t)qb * un_stride : nullptr;
                    const int walk = Sparse ? (int)esimd::block_load<uint32_t, 1>(ul)[0] * kpool : max_kv;
                    for (int kv0 = 0; kv0 < walk; kv0 += kBK) {
                        int kn = std::min(kBK, walk - kv0);
                        // Cell of each of the 16 columns, and the tokens that chose it (sparse).
                        esimd::simd<int, kBK> kv_ids(kv0, 1);
                        esimd::simd<uint32_t, kBK> chosen(0xffu);
                        if constexpr (Sparse) {
                            for (int b = 0; b * kpool < kn; ++b) {
                                const uint32_t e = esimd::block_load<uint32_t, 1>(ul + 1 + kv0 / kpool + b)[0];
                                for (int j = 0; j < kpool; ++j) {
                                    const int cell = (int)(e >> 8) * kpool + j;
                                    kv_ids[b * kpool + j] = cell;
                                    chosen[b * kpool + j] = cell < max_kv ? (e & 0xffu) : 0u;
                                }
                            }
                            // Only the last block can be incomplete: its missing cells are not read.
                            while (kn > 0 && kv_ids[kn - 1] >= max_kv) --kn;
                        }
                        // Cooperatively stage K[kv0..kv0+16] in VNNI B-layout for Q @ K^T (2 dim-tiles/thread).
                        for (int dt = 0; dt < 2; ++dt) {
                            const int d = lid * 2 + dt;
                            const int dim0 = d * 16;
                            esimd::simd<uint32_t, 128> b_u32(0u);
                            for (int tk = 0; tk < kn; ++tk) {
                                const float* kp = kc + (size_t)(int)kv_ids[tk] * kv_stride + kv_col + dim0;
                                esimd::simd<bf16, 16> kb = esimd::block_load<float, 16>(kp);
                                const esimd::simd<uint32_t, 8> k32 = kb.template bit_cast_view<uint32_t>();
                                b_u32.template select<8, 16>(tk) = k32;
                            }
                            esimd::slm_block_store<uint32_t, 128>((uint32_t)(d * 512), b_u32);
                        }
                        // Also stage V[kv0..kv0+16] in VNNI B-layout for P @ V into second 8 KB half (1 barrier!).
                        for (int dt = 0; dt < 2; ++dt) {
                            const int d = lid * 2 + dt;
                            const int dim0 = d * 16;
                            esimd::simd<bf16, 256> v_vnni(bf16(0.f));
                            for (int kp = 0; kp < 8; ++kp) {
                                const int tk0 = 2 * kp;
                                const int tk1 = 2 * kp + 1;
                                if (tk0 < kn) {
                                    const float* vp0 = vc + (size_t)(int)kv_ids[tk0] * kv_stride + kv_col + dim0;
                                    v_vnni.template select<16, 2>(kp * 32) = esimd::block_load<float, 16>(vp0);
                                }
                                if (tk1 < kn) {
                                    const float* vp1 = vc + (size_t)(int)kv_ids[tk1] * kv_stride + kv_col + dim0;
                                    v_vnni.template select<16, 2>(kp * 32 + 1) = esimd::block_load<float, 16>(vp1);
                                }
                            }
                            esimd::slm_block_store<bf16, 256>(kKVSlm + (uint32_t)(d * 512), v_vnni);
                        }
                        esimd::barrier();

                        if (active_h) {
                            // 1. S = Q @ K^T (8 x 16) via 16 xmx::dpas<8, 8>.
                            esimd::simd<float, kMQ * kBK> sc(0.f);
#pragma unroll
                            for (int d = 0; d < kDTiles; ++d) {
                                const esimd::simd<bf16, 256> kb =
                                    esimd::slm_block_load<bf16, 256>((uint32_t)(d * 512));
                                esimd::simd<bf16, 128> qa;
#pragma unroll
                                for (int r = 0; r < kMQ; ++r) {
                                    qa.template select<16, 1>(r * 16) = q_reg.template select<16, 1>(r * kD + d * 16);
                                }
                                sc = xmx::dpas<8, 8, float, float, bf16, bf16>(sc, kb, qa);
                            }

                            // 2. Causal mask + online softmax -> P (8 x 16 bf16) and rescale o_acc.
                            esimd::simd<bf16, kMQ * kBK> p_bf16(bf16(0.f));
                            for (int r = 0; r < qm; ++r) {
                                const int q_pos = dense_pos0 + q0 + r;
                                esimd::simd<float, kBK> sr = sc.template select<kBK, 1>(r * kBK);
                                esimd::simd_mask<kBK> invalid = (kv_ids > q_pos);
                                if constexpr (Sparse) invalid |= ((chosen >> (uint32_t)r) & 1u) == 0u;
                                sr.merge(-1e30f, invalid);
                                const float cm = esimd::hmax<float>(sr);
                                const float old_m = m_run[r];
                                const float new_m = (cm > old_m) ? cm : old_m;
                                const float alpha = esimd::exp(esimd::simd<float, 1>(old_m - new_m))[0];
                                esimd::simd<float, kBK> pr = esimd::exp(sr - new_m);
                                pr.merge(0.f, invalid);
                                const float l_new = l_run[r] * alpha + esimd::reduce<float>(pr, std::plus<>{});
                                m_run[r] = new_m;
                                l_run[r] = l_new;
                                p_bf16.template select<kBK, 1>(r * kBK) = pr;
                                if (alpha != 1.f) {
                                    o_acc.template select<kD, 1>(r * kD) *= alpha;
                                }
                            }

                            // 3. O += P @ V (8 x 256) via 16 xmx::dpas<8, 8>.
#pragma unroll
                            for (int d = 0; d < kDTiles; ++d) {
                                const esimd::simd<bf16, 256> vb =
                                    esimd::slm_block_load<bf16, 256>(kKVSlm + (uint32_t)(d * 512));
                                esimd::simd<float, 128> ot;
#pragma unroll
                                for (int r = 0; r < kMQ; ++r) {
                                    ot.template select<16, 1>(r * 16) = o_acc.template select<16, 1>(r * kD + d * 16);
                                }
                                ot = xmx::dpas<8, 8, float, float, bf16, bf16>(ot, vb, p_bf16);
#pragma unroll
                                for (int r = 0; r < kMQ; ++r) {
                                    o_acc.template select<16, 1>(r * kD + d * 16) = ot.template select<16, 1>(r * 16);
                                }
                            }
                        }
                        esimd::barrier();
                    }

                    if (!active_h) return;
                    for (int r = 0; r < qm; ++r) {
                        const float inv_l = 1.f / l_run[r];
                        const size_t off = ((size_t)(q0 + r) * n_head + head) * kD;
                        const float* gp = gate + off;
                        float* op = o + off;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const esimd::simd<float, 64> gv = esimd::block_load<float, 64>(gp + p * 64);
                            const esimd::simd<float, 64> ov =
                                (o_acc.template select<64, 1>(r * kD + p * 64) * inv_l) * (1.f / (1.f + esimd::exp(-gv)));
                            ov.copy_to(op + p * 64);
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

int rsycl_dpas_i8_prefill(rsycl_ctx* c, const int8_t* w_vnni, const float* scale, const float* x, float* y, int rows,
                          int cols, int tokens) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || (cols % kKCall) != 0) return 2;
    const int rc = ensure_x_bf16(c, x, (size_t)tokens * (size_t)cols);
    if (rc != 0) return rc;
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    if (tiles < 16) {
        return launch_dpas_i8_pf<8, 1, 8>(c, w_vnni, scale, c->x_bf16, y, rows, cols, tokens);
    }
    if (tokens >= 64) {
        return launch_dpas_i8_pf<16, 4, 8>(c, w_vnni, scale, c->x_bf16, y, rows, cols, tokens);
    }
    return launch_dpas_i8_pf<8, 4, 8>(c, w_vnni, scale, c->x_bf16, y, rows, cols, tokens);
}

int rsycl_hc_down_dpas_prefill(rsycl_ctx* c, const int8_t* w_vnni, const float* scale, const float* xn, float* lo2,
                               float* inj_out, int rows, int cols, int low_rank, int count, int tokens) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || low_rank <= 0 || count <= 0 || (cols % kKCall) != 0) return 2;
    const int rc = ensure_x_bf16(c, xn, (size_t)tokens * (size_t)cols);
    if (rc != 0) return rc;
    return launch_hc_down_pf(c, w_vnni, scale, c->x_bf16, lo2, inj_out, rows, cols, low_rank, count, tokens);
}

int rsycl_hc_up_mix_dpas_prefill(rsycl_ctx* c, const int8_t* w_vnni, const float* scale, const float* lo2,
                                 const float* xn, float* y, int ne, int count, int low_rank, int tokens) {
    if (ne <= 0 || count <= 0 || low_rank <= 0 || tokens <= 0 || (ne % kW) != 0 || (low_rank % kGroup) != 0) return 2;
    const int rc = ensure_x_bf16(c, lo2, (size_t)tokens * (size_t)low_rank);
    if (rc != 0) return rc;
    return launch_hc_up_mix_pf(c, w_vnni, scale, c->x_bf16, xn, y, ne, count, low_rank, tokens);
}

int rsycl_swiglu_split(rsycl_ctx* c, const float* gu, float* h_out, int tokens, int inter) {
    if (tokens <= 0 || inter <= 0) return 2;
    const size_t total = (size_t)tokens * (size_t)inter;
    constexpr size_t WG = 256;
    const size_t gsz = ((total + WG - 1) / WG) * WG;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gsz), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
                const size_t idx = it.get_global_id(0);
                if (idx >= total) return;
                const size_t r = idx / (size_t)inter;
                const size_t col = idx % (size_t)inter;
                const float* row = gu + r * (size_t)(2 * inter);
                const float g = row[col];
                const float u = row[col + (size_t)inter];
                h_out[idx] = (g / (1.f + sycl::exp(-g))) * u;
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_moe_route_prefill(rsycl_ctx* c, const float* logits, const float* x, const float* shared_gate_w, float* wts,
                            float* gl, uint32_t* exp_counts, uint32_t* exp_offsets, uint32_t* slot_exp,
                            uint32_t* slot_local, uint32_t* sorted_tok, uint32_t* sorted_slot, uint32_t* work_buf,
                            int n_expert, int n_used, int hidden, int tokens) {
    if (tokens <= 0 || n_expert <= 0 || n_expert > 1024 || n_used <= 0 || n_used > 16 || hidden <= 0) return 2;
    try {
        rsycl_rec(c, c->q.fill(exp_counts, (uint32_t)0, (size_t)n_expert));

        constexpr int kSg = 16;
        constexpr int kSgs = 4;
        constexpr int kWg = kSg * kSgs;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            auto s_val = sycl::local_accessor<float, 1>(sycl::range<1>(kSgs), h);
            auto s_id = sycl::local_accessor<int, 1>(sycl::range<1>(kSgs), h);
            auto s_picked = sycl::local_accessor<int, 1>(sycl::range<1>(16), h);
            auto s_pvals = sycl::local_accessor<float, 1>(sycl::range<1>(16), h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)tokens * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                               auto sg = it.get_sub_group();
                               const int t = (int)it.get_group(0);
                               const int lid = (int)it.get_local_id(0);
                               const int sg_id = lid / kSg;
                               const int lane = lid % kSg;

                               const float* lrow = logits + (size_t)t * n_expert;
                               float lmax = -1e30f;
                               for (int e = lid; e < n_expert; e += kWg) lmax = sycl::fmax(lmax, lrow[e]);
                               lmax = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>());
                               if (lane == 0) s_val[sg_id] = lmax;
                               sycl::group_barrier(it.get_group());
                               float mx = s_val[0];
                               for (int s = 1; s < kSgs; ++s) mx = sycl::fmax(mx, s_val[s]);

                               float lsum = 0.f;
                               for (int e = lid; e < n_expert; e += kWg) lsum += sycl::exp(lrow[e] - mx);
                               lsum = sycl::reduce_over_group(sg, lsum, sycl::plus<float>());
                               if (lane == 0) s_val[sg_id] = lsum;
                               sycl::group_barrier(it.get_group());
                               float sum = 0.f;
                               for (int s = 0; s < kSgs; ++s) sum += s_val[s];
                               const float inv_s = 1.f / sum;

                               for (int k = 0; k < n_used; ++k) {
                                   float best = -1e30f;
                                   int best_e = n_expert;
                                   for (int e = lid; e < n_expert; e += kWg) {
                                       bool used = false;
                                       for (int p = 0; p < k; ++p) {
                                           if (s_picked[p] == e) {
                                               used = true;
                                               break;
                                           }
                                       }
                                       if (!used) {
                                           const float v = lrow[e];
                                           if (v > best || (v == best && e < best_e)) {
                                               best = v;
                                               best_e = e;
                                           }
                                       }
                                   }
                                   const float sg_best = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
                                   const int cand = (best == sg_best) ? best_e : n_expert;
                                   const int sg_e = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
                                   if (lane == 0) {
                                       s_val[sg_id] = sg_best;
                                       s_id[sg_id] = sg_e;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (lid == 0) {
                                       float b = s_val[0];
                                       int be = s_id[0];
                                       for (int s = 1; s < kSgs; ++s) {
                                           if (s_val[s] > b || (s_val[s] == b && s_id[s] < be)) {
                                               b = s_val[s];
                                               be = s_id[s];
                                           }
                                       }
                                       s_picked[k] = be;
                                       s_pvals[k] = sycl::exp(b - mx) * inv_s;
                                   }
                                   sycl::group_barrier(it.get_group());
                               }

                               if (lid == 0) {
                                   float top_sum = 0.f;
                                   for (int k = 0; k < n_used; ++k) top_sum += s_pvals[k];
                                   const float norm = 1.f / sycl::fmax(top_sum, 1.f / 16384.f);
                                   for (int k = 0; k < n_used; ++k) {
                                       const int e = s_picked[k];
                                       const size_t slot = (size_t)t * n_used + k;
                                       wts[slot] = s_pvals[k] * norm;
                                       slot_exp[slot] = (uint32_t)e;
                                       sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                        sycl::memory_scope::device,
                                                        sycl::access::address_space::global_space>
                                           ac(exp_counts[e]);
                                       slot_local[slot] = ac.fetch_add(1u);
                                   }
                               }

                               if (shared_gate_w) {
                                   const float* xrow = x + (size_t)t * hidden;
                                   float dot = 0.f;
                                   for (int i = lid; i < hidden; i += kWg) dot += xrow[i] * shared_gate_w[i];
                                   dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                                   if (lane == 0) s_val[sg_id] = dot;
                                   sycl::group_barrier(it.get_group());
                                   if (lid == 0) {
                                       float d = 0.f;
                                       for (int s = 0; s < kSgs; ++s) d += s_val[s];
                                       gl[t] = d;
                                   }
                               }
                           });
        }));

        // Pass 2: exclusive prefix-sum + flat 32-row work-list (`work_buf[0] = num_works`, triplets `(e, start, cnt)`).
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.single_task([=]() {
                uint32_t acc = 0;
                uint32_t nw = 0;
                for (int e = 0; e < n_expert; ++e) {
                    exp_offsets[e] = acc;
                    const uint32_t cnt = exp_counts[e];
                    for (uint32_t b0 = 0; b0 < cnt; b0 += (uint32_t)kMoeBlockRows) {
                        const uint32_t chunk =
                            (cnt - b0 < (uint32_t)kMoeBlockRows) ? (cnt - b0) : (uint32_t)kMoeBlockRows;
                        work_buf[1 + 3 * nw] = (uint32_t)e;
                        work_buf[1 + 3 * nw + 1] = acc + b0;
                        work_buf[1 + 3 * nw + 2] = chunk;
                        ++nw;
                    }
                    acc += cnt;
                }
                exp_offsets[n_expert] = acc;
                work_buf[0] = nw;
            });
        }));

        // Pass 3: scatter slots into expert-grouped order.
        const size_t total_slots = (size_t)tokens * (size_t)n_used;
        constexpr size_t SWG = 256;
        const size_t gsz = ((total_slots + SWG - 1) / SWG) * SWG;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gsz), sycl::range<1>(SWG)), [=](sycl::nd_item<1> it) {
                const size_t s = it.get_global_id(0);
                if (s >= total_slots) return;
                const uint32_t e = slot_exp[s];
                const uint32_t pos = exp_offsets[e] + slot_local[s];
                sorted_tok[pos] = (uint32_t)(s / (size_t)n_used);
                sorted_slot[pos] = (uint32_t)s;
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_moe_dpas_gu_prefill(rsycl_ctx* c, const float* x, const void* blobs, const uint32_t* work_buf,
                              const uint32_t* sorted_tok, const uint32_t* sorted_slot, void* h_bf16_out, int max_works,
                              int tokens, int H, int I, int g32, size_t expert_stride, size_t gu_codes_off,
                              size_t gu_scales_off) {
    if (max_works <= 0 || tokens <= 0 || H <= 0 || I <= 0 || (H % kGroup) != 0 || (I % kW) != 0) return 2;
    const int rc = ensure_x_bf16(c, x, (size_t)tokens * (size_t)H);
    if (rc != 0) return rc;
    const uint8_t* b = static_cast<const uint8_t*>(blobs);
    uint16_t* ho = static_cast<uint16_t*>(h_bf16_out);
    if (g32) {
        return launch_moe_gu_pf<true>(c, c->x_bf16, b, work_buf, sorted_tok, sorted_slot, ho, max_works, H, I,
                                      expert_stride, gu_codes_off, gu_scales_off);
    }
    return launch_moe_gu_pf<false>(c, c->x_bf16, b, work_buf, sorted_tok, sorted_slot, ho, max_works, H, I,
                                   expert_stride, gu_codes_off, gu_scales_off);
}

int rsycl_moe_dpas_dn_prefill(rsycl_ctx* c, const void* h_bf16_in, const void* blobs, const uint32_t* work_buf,
                              const uint32_t* sorted_slot, float* out_buf, int max_works, int H, int I, int g32,
                              size_t expert_stride, size_t dn_codes_off, size_t dn_scales_off) {
    if (max_works <= 0 || H <= 0 || I <= 0 || (H % kW) != 0 || (I % kGroup) != 0) return 2;
    const uint8_t* b = static_cast<const uint8_t*>(blobs);
    const uint16_t* hi = static_cast<const uint16_t*>(h_bf16_in);
    if (g32) {
        return launch_moe_dn_pf<true>(c, hi, b, work_buf, sorted_slot, out_buf, max_works, H, I, expert_stride,
                                      dn_codes_off, dn_scales_off);
    }
    return launch_moe_dn_pf<false>(c, hi, b, work_buf, sorted_slot, out_buf, max_works, H, I, expert_stride,
                                   dn_codes_off, dn_scales_off);
}

int rsycl_qsa_attend_dense_prefill(rsycl_ctx* c, const float* q, const float* kc, const float* vc, const float* gate,
                                   float* o, int n_head, int n_kv, int hd, int n, int dense_pos0) {
    if (n <= 0 || n_head <= 0 || n_kv <= 0 || dense_pos0 < 0 || (n_head % n_kv) != 0) return 2;
    return launch_qsa_flash_xmx<false>(c, q, kc, vc, gate, o, n_head, n_kv, hd, n, dense_pos0, nullptr, 0, 0);
}

// `rsycl_qsa_scores` for many tokens, also f32: a thread keeps the queries of 4 tokens in registers and
// walks a tile of the pooled keys; the 8 threads of a work-group (32 tokens) share the tile in L1.
int rsycl_qsa_scores_prefill(rsycl_ctx* c, const float* q, const float* pooled, float* scores, int pos0, int idx_heads,
                             int ihd, int kpool, int nbmax, int n) {
    constexpr int kT = 4, kH = 4, kDim = 128, kTile = 128;
    if (n <= 0 || nbmax <= 0 || idx_heads != kH || ihd != kDim || kpool <= 0) return 2;
    const size_t groups = (size_t)(n + kT * 8 - 1) / (kT * 8);
    const size_t tiles = (size_t)(nbmax + kTile - 1) / kTile;
    const float wgt = 1.f / std::sqrt((float)kDim);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<QsaScoresPfK>(
                sycl::nd_range<2>({tiles, groups * 8}, {1, 8}),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    const int b0 = (int)it.get_group(0) * kTile;
                    const int t0 = (int)it.get_global_id(1) * kT;
                    const int m = std::min(kT, n - t0);
                    if (m <= 0) return;
                    // blocks complete at the last of the 4 tokens; at token t: (pos0 + t + 1) / kpool
                    const int b1 = std::min(std::min(b0 + kTile, nbmax), (pos0 + t0 + m) / kpool);
                    if (b0 >= b1) return;
                    esimd::simd<float, kT * kH * kDim> qr;
                    for (int r = 0; r < m * kH; ++r)
                        for (int p = 0; p < 2; ++p)
                            qr.template select<64, 1>(r * kDim + p * 64) =
                                esimd::block_load<float, 64>(q + ((size_t)t0 * kH + r) * kDim + p * 64);
                    esimd::simd<float, kT * 16> out;
                    for (int bb = b0; bb < b1; bb += 16) {
                        const int bn = std::min(16, b1 - bb);
                        for (int b = 0; b < bn; ++b) {
                            esimd::simd<float, kDim> pk;
                            pk.template select<64, 1>(0) =
                                esimd::block_load<float, 64>(pooled + (size_t)(bb + b) * kDim);
                            pk.template select<64, 1>(64) =
                                esimd::block_load<float, 64>(pooled + (size_t)(bb + b) * kDim + 64);
                            for (int t = 0; t < m; ++t) {
                                esimd::simd<float, kH> d;
#pragma unroll
                                for (int hh = 0; hh < kH; ++hh) {
                                    const int r = (t * kH + hh) * kDim;
                                    esimd::simd<float, 32> a =
                                        qr.template select<32, 1>(r) * pk.template select<32, 1>(0);
                                    a += qr.template select<32, 1>(r + 32) * pk.template select<32, 1>(32);
                                    a += qr.template select<32, 1>(r + 64) * pk.template select<32, 1>(64);
                                    a += qr.template select<32, 1>(r + 96) * pk.template select<32, 1>(96);
                                    d[hh] = esimd::reduce<float>(a, std::plus<>{});
                                }
                                d = esimd::max<float>(d, esimd::simd<float, kH>(0.f));
                                out[t * 16 + b] = esimd::reduce<float>(d, std::plus<>{}) * wgt;
                            }
                        }
                        for (int t = 0; t < m; ++t) {
                            const int seen = std::min(bn, (pos0 + t0 + t + 1) / kpool - bb);
                            float* dst = scores + (size_t)(t0 + t) * nbmax + bb;
                            if (seen >= 16) {
                                esimd::simd<float, 16> v = out.template select<16, 1>(t * 16);
                                v.copy_to(dst);
                            } else {
                                for (int b = 0; b < seen; ++b)
                                    esimd::block_store<float, 1>(dst + b, esimd::simd<float, 1>((float)out[t * 16 + b]));
                            }
                        }
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// Union of the KV blocks chosen by each group of 8 tokens: a merge of their ascending lists.
// `cells`/`count` come from `rsycl_qsa_select`: per token its blocks (`kpool` cells each, ascending),
// then the cells of its incomplete block. `un[g * un_stride]` = entries, then `block << 8 | tokens`.
int rsycl_qsa_union(rsycl_ctx* c, const uint32_t* cells, const uint32_t* count, uint32_t* un, int pos0, int kpool,
                    int stride, int un_stride, int n) {
    if (n <= 0 || kpool <= 0 || pos0 < 0) return 2;
    const size_t groups = (size_t)(n + 7) / 8;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<QsaUnionK>(
                sycl::nd_range<1>(groups, 1), [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    constexpr uint32_t kEnd = 0xffffffffu;
                    const size_t g = it.get_group(0);
                    const uint32_t t0 = (uint32_t)g * 8;
                    const uint32_t m = std::min(8u, (uint32_t)n - t0);
                    const uint32_t kp = (uint32_t)kpool;
                    uint32_t* out = un + g * (size_t)un_stride;
                    const esimd::simd<uint32_t, 8> lane(0u, 1u);
                    const esimd::simd_mask<8> live = lane < m;
                    esimd::simd<uint32_t, 8> cnt(0u);
                    for (uint32_t r = 0; r < m; ++r) cnt[r] = esimd::block_load<uint32_t, 1>(count + t0 + r)[0];
                    const esimd::simd<uint32_t, 8> full = cnt / kp;  // complete blocks of each list
                    // the incomplete block of a token, last in its list, if it has one
                    const esimd::simd<uint32_t, 8> pos = lane + (uint32_t)pos0 + t0;
                    esimd::simd<uint32_t, 8> tail = (pos + 1u) / kp;
                    tail.merge(esimd::simd<uint32_t, 8>(kEnd), !live | (cnt % kp == 0u));
                    esimd::simd<uint32_t, 8> at(0u), cur(kEnd);
                    const esimd::simd<uint32_t, 8> row = (lane + t0) * (uint32_t)stride;
                    auto fetch = [&](esimd::simd_mask<8> who) [[intel::sycl_explicit_simd]] {
                        const esimd::simd_mask<8> in = who & (at < full);
                        esimd::simd<uint32_t, 8> v =
                            esimd::gather<uint32_t, 8>(cells, (row + at * kp) * 4u, in, esimd::simd<uint32_t, 8>(0u));
                        cur.merge(v / kp, in);
                        cur.merge(tail, who & (at == full));
                        cur.merge(esimd::simd<uint32_t, 8>(kEnd), who & (at > full));
                    };
                    fetch(live);
                    const esimd::simd<uint32_t, 8> bit = esimd::simd<uint32_t, 8>(1u) << lane;
                    uint32_t k = 0;
                    for (;;) {
                        const uint32_t b = esimd::hmin<uint32_t>(cur);
                        if (b == kEnd || k + 1 >= (uint32_t)un_stride) break;
                        const esimd::simd_mask<8> who = cur == b;
                        esimd::simd<uint32_t, 8> w(0u);
                        w.merge(bit, who);
                        const esimd::simd<uint32_t, 1> e(b << 8 | esimd::reduce<uint32_t>(w, std::plus<>{}));
                        esimd::block_store<uint32_t, 1>(out + 1 + k, e);
                        ++k;
                        at.merge(at + 1u, who);
                        fetch(who);
                    }
                    esimd::block_store<uint32_t, 1>(out, esimd::simd<uint32_t, 1>(k));
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_qsa_attend_sparse_prefill(rsycl_ctx* c, const float* q, const float* kc, const float* vc, const uint32_t* un,
                                    const float* gate, float* o, int n_head, int n_kv, int hd, int un_stride,
                                    int kpool, int n, int pos0) {
    if (n <= 0 || n_head <= 0 || n_kv <= 0 || pos0 < 0 || (n_head % n_kv) != 0) return 2;
    return launch_qsa_flash_xmx<true>(c, q, kc, vc, gate, o, n_head, n_kv, hd, n, pos0, un, un_stride, kpool);
}

// ---- 6. DeltaNet Chunked WY XMX/DPAS Prefill (`C = 32`, `hd == 128`, `n >= 32`) -------------------

namespace {

constexpr int kDnC = 32;
constexpr int kDnD = 128;

class DnWyPreK;
class DnWyScanK;
class DnWyNormGateK;

int ensure_dn_pf(rsycl_ctx* c, size_t bytes) {
    try {
        if (c->dn_pf_cap < bytes) {
            c->q.wait();
            if (c->dn_pf) sycl::free(c->dn_pf, c->q);
            const size_t cap = ((bytes + 4095) / 4096) * 4096;
            c->dn_pf = static_cast<uint8_t*>(sycl::aligned_alloc_device(4096, cap, c->q));
            if (!c->dn_pf) {
                c->dn_pf_cap = 0;
                return 1;
            }
            c->dn_pf_cap = cap;
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

int rsycl_dn_delta_norm_gate_prefill(rsycl_ctx* c, const float* conv, const float* ba, const float* qkvz,
                                     const float* dt_bias, const float* a, const float* norm_w, float* ssm,
                                     float* normed, int n, int n_v, int n_k, int hd, int ch, int qk, int stride,
                                     float eps) {
    if (n <= 0 || n_v <= 0 || n_k <= 0 || hd != kDnD) return 2;
    const int n_chunks = (n + kDnC - 1) / kDnC;
    const size_t units = (size_t)n_chunks * (size_t)n_v;
    const size_t sz_w = units * kDnC * kDnD * sizeof(uint16_t);
    const size_t sz_q = sz_w;
    const size_t sz_k = sz_w;
    const size_t sz_qk = units * kDnC * kDnC * sizeof(uint16_t);
    const size_t off_w = 0;
    const size_t off_q = off_w + sz_w;
    const size_t off_k = off_q + sz_q;
    const size_t off_qk = off_k + sz_k;
    const size_t off_u = ((off_qk + sz_qk) + 63) & ~(size_t)63;
    const size_t sz_u = units * kDnC * kDnD * sizeof(float);
    const size_t off_ge = off_u + sz_u;
    const size_t total_bytes = off_ge + units * sizeof(float);
    if (ensure_dn_pf(c, total_bytes) != 0) return 1;

    uint16_t* w_pre = reinterpret_cast<uint16_t*>(c->dn_pf + off_w);
    uint16_t* q_g = reinterpret_cast<uint16_t*>(c->dn_pf + off_q);
    uint16_t* k_end = reinterpret_cast<uint16_t*>(c->dn_pf + off_k);
    uint16_t* qk_lo = reinterpret_cast<uint16_t*>(c->dn_pf + off_qk);
    float* u_pre = reinterpret_cast<float*>(c->dn_pf + off_u);
    float* g_end_buf = reinterpret_cast<float*>(c->dn_pf + off_ge);

    try {
        // Pass 1: ESIMD XMX parallel WY precompute across all `(chunk, head)` units (`units` WGs x 4 threads).
        // Each thread owns 8 rows of the 32-row chunk; K@K^T, Q@K^T, T@K and T@V all run on `xmx::dpas<8, 8>`,
        // and T = (I + A)^{-1} runs barrier-free across 4 threads x 8 columns in registers.
        constexpr uint32_t kPreSlmB = 0;                   // 8192 B (16 VNNI B-blocks x 512 B)
        constexpr uint32_t kPreSlmA = kPreSlmB + 8192;     // 4096 B (A[32][32] f32)
        constexpr uint32_t kPreSlmT = kPreSlmA + 4096;     // 4096 B (T[32][32] f32)
        constexpr uint32_t kPreSlmG = kPreSlmT + 4096;     // 256 B (gc[32], bt[32])
        constexpr uint32_t kPreSlmTot = kPreSlmG + 256;    // 16640 B
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<DnWyPreK>(
                sycl::nd_range<1>(units * 4, 4),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<kPreSlmTot>();
                    const size_t u = it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    const int c_idx = (int)(u / (size_t)n_v);
                    const int hh = (int)(u % (size_t)n_v);
                    const int kh = hh % n_k;
                    const int t0 = c_idx * kDnC;
                    const int clen = std::min(kDnC, n - t0);
                    const int r0 = lid * 8;
                    const float dt_b = dt_bias[hh];
                    const float a_h = a[hh];

                    // 1. Compute g, beta for this thread's 8 rows -> SLM, then inclusive prefix-sum gc[0..31].
                    esimd::simd<float, 8> g_my(0.f), b_my(0.f);
                    for (int r = 0; r < 8; ++r) {
                        const int i = r0 + r;
                        if (i < clen) {
                            const int t = t0 + i;
                            const float sp = ba[(size_t)t * 2 * n_v + n_v + hh] + dt_b;
                            g_my[r] = (sp > 20.f ? sp : esimd::log(esimd::simd<float, 1>(1.f + esimd::exp(esimd::simd<float, 1>(sp))[0]))[0]) * a_h;
                            b_my[r] = 1.f / (1.f + esimd::exp(esimd::simd<float, 1>(-ba[(size_t)t * 2 * n_v + hh]))[0]);
                        }
                    }
                    esimd::slm_block_store<float, 8>(kPreSlmG + (uint32_t)(r0 * 4), g_my);
                    esimd::slm_block_store<float, 8>(kPreSlmG + 128 + (uint32_t)(r0 * 4), b_my);
                    esimd::barrier();

                    esimd::simd<float, kDnC> gc_all = esimd::slm_block_load<float, kDnC>(kPreSlmG);
                    const esimd::simd<float, kDnC> bt_all = esimd::slm_block_load<float, kDnC>(kPreSlmG + 128);
                    for (int i = 1; i < kDnC; ++i) gc_all[i] = gc_all[i - 1] + gc_all[i];
                    const float g_end = gc_all[clen - 1];
                    if (lid == 0) g_end_buf[u] = g_end;

                    // 2. Load 8 rows of K into registers, write K_end, stage K^T (VNNI) into SLM (4 blocks/thread).
                    esimd::simd<float, 8 * kDnD> k_reg(0.f);
                    uint16_t* ke_u = k_end + u * kDnC * kDnD;
                    for (int r = 0; r < 8; ++r) {
                        const int i = r0 + r;
                        if (i < clen) {
                            const float* kp = conv + (size_t)(t0 + i) * ch + (size_t)qk + (size_t)kh * kDnD;
                            const esimd::simd<float, 64> k0 = esimd::block_load<float, 64>(kp);
                            const esimd::simd<float, 64> k1 = esimd::block_load<float, 64>(kp + 64);
                            k_reg.template select<64, 1>(r * kDnD) = k0;
                            k_reg.template select<64, 1>(r * kDnD + 64) = k1;
                            const float eg = esimd::exp(esimd::simd<float, 1>(g_end - gc_all[i]))[0];
                            esimd::simd<bf16, 64> ke0 = k0 * eg;
                            esimd::simd<bf16, 64> ke1 = k1 * eg;
                            esimd::simd<uint16_t, 64> u0 = ke0.template bit_cast_view<uint16_t>();
                            esimd::simd<uint16_t, 64> u1 = ke1.template bit_cast_view<uint16_t>();
                            u0.copy_to(ke_u + (size_t)i * kDnD);
                            u1.copy_to(ke_u + (size_t)i * kDnD + 64);
                        } else {
                            const esimd::simd<uint16_t, 64> z(0u);
                            z.copy_to(ke_u + (size_t)i * kDnD);
                            z.copy_to(ke_u + (size_t)i * kDnD + 64);
                        }
                    }
                    // Stage K^T in VNNI B-layout: 16 blocks `[nb=0..1][kb=0..7]` -> thread lid builds 8 half-blocks?
                    // Even simpler: each thread writes its 8 rows (half of one nb=0 or nb=1) into K_slm_row, then
                    // each thread builds 4 full 16x16 VNNI blocks! Use `kPreSlmT` (only 4 KB, not enough for 8 KB);
                    // instead pack directly from global `conv` (L1-resident!) for blocks `blk = lid*4 .. lid*4+3`!
                    for (int u_blk = 0; u_blk < 4; ++u_blk) {
                        const int blk = lid * 4 + u_blk;
                        const int nb = blk / 8;
                        const int kb = blk % 8;
                        esimd::simd<uint32_t, 128> bk(0u);
                        for (int row = 0; row < 16; ++row) {
                            const int i = nb * 16 + row;
                            if (i < clen) {
                                const float* kp =
                                    conv + (size_t)(t0 + i) * ch + (size_t)qk + (size_t)kh * kDnD + kb * 16;
                                esimd::simd<bf16, 16> kr = esimd::block_load<float, 16>(kp);
                                bk.template select<8, 16>(row) = kr.template bit_cast_view<uint32_t>();
                            }
                        }
                        esimd::slm_block_store<uint32_t, 128>(kPreSlmB + (uint32_t)(blk * 512), bk);
                    }
                    esimd::barrier();

                    // 3. A_raw = K_reg[8, 128] @ K^T[128, 32] via 16 xmx::dpas<8, 8> -> write A[r0..r0+7, 0..31] to SLM.
                    esimd::simd<float, 128> kk0(0.f), kk1(0.f);
#pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        esimd::simd<bf16, 128> ka;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            ka.template select<16, 1>(r * 16) = k_reg.template select<16, 1>(r * kDnD + kb * 16);
                        }
                        const esimd::simd<bf16, 256> b0 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)(kb * 512));
                        const esimd::simd<bf16, 256> b1 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)((8 + kb) * 512));
                        kk0 = xmx::dpas<8, 8, float, float, bf16, bf16>(kk0, b0, ka);
                        kk1 = xmx::dpas<8, 8, float, float, bf16, bf16>(kk1, b1, ka);
                    }
                    const esimd::simd<int, 16> j_lo(0, 1), j_hi(16, 1);
                    for (int r = 0; r < 8; ++r) {
                        const int i = r0 + r;
                        esimd::simd<float, 16> a0(0.f), a1(0.f);
                        if (i < clen) {
                            const float gci = gc_all[i];
                            const float bti = bt_all[i];
                            esimd::simd<float, 16> eg0 = esimd::exp(gci - gc_all.template select<16, 1>(0)) * bti;
                            esimd::simd<float, 16> eg1 = esimd::exp(gci - gc_all.template select<16, 1>(16)) * bti;
                            a0 = kk0.template select<16, 1>(r * 16) * eg0;
                            a1 = kk1.template select<16, 1>(r * 16) * eg1;
                            a0.merge(0.f, j_lo >= i);
                            a1.merge(0.f, j_hi >= i);
                        }
                        esimd::slm_block_store<float, 16>(kPreSlmA + (uint32_t)(i * kDnC * 4), a0);
                        esimd::slm_block_store<float, 16>(kPreSlmA + (uint32_t)((i * kDnC + 16) * 4), a1);
                    }

                    // 4. Load Q[r0..r0+7], write Q_g, compute QK_lo = Q @ K^T via 16 xmx::dpas<8, 8> -> global.
                    esimd::simd<float, 128> qk0(0.f), qk1(0.f);
                    uint16_t* qg_u = q_g + u * kDnC * kDnD;
                    {
                        esimd::simd<bf16, 8 * kDnD> q_bf(bf16(0.f));
                        for (int r = 0; r < 8; ++r) {
                            const int i = r0 + r;
                            if (i < clen) {
                                const float* qp = conv + (size_t)(t0 + i) * ch + (size_t)kh * kDnD;
                                const esimd::simd<float, 64> q0 = esimd::block_load<float, 64>(qp);
                                const esimd::simd<float, 64> q1 = esimd::block_load<float, 64>(qp + 64);
                                q_bf.template select<64, 1>(r * kDnD) = q0;
                                q_bf.template select<64, 1>(r * kDnD + 64) = q1;
                                const float eg = esimd::exp(esimd::simd<float, 1>(gc_all[i]))[0];
                                esimd::simd<bf16, 64> qg0 = q0 * eg;
                                esimd::simd<bf16, 64> qg1 = q1 * eg;
                                esimd::simd<uint16_t, 64> u0 = qg0.template bit_cast_view<uint16_t>();
                                esimd::simd<uint16_t, 64> u1 = qg1.template bit_cast_view<uint16_t>();
                                u0.copy_to(qg_u + (size_t)i * kDnD);
                                u1.copy_to(qg_u + (size_t)i * kDnD + 64);
                            } else {
                                const esimd::simd<uint16_t, 64> z(0u);
                                z.copy_to(qg_u + (size_t)i * kDnD);
                                z.copy_to(qg_u + (size_t)i * kDnD + 64);
                            }
                        }
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            esimd::simd<bf16, 128> qa;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                qa.template select<16, 1>(r * 16) = q_bf.template select<16, 1>(r * kDnD + kb * 16);
                            }
                            const esimd::simd<bf16, 256> b0 =
                                esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)(kb * 512));
                            const esimd::simd<bf16, 256> b1 =
                                esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)((8 + kb) * 512));
                            qk0 = xmx::dpas<8, 8, float, float, bf16, bf16>(qk0, b0, qa);
                            qk1 = xmx::dpas<8, 8, float, float, bf16, bf16>(qk1, b1, qa);
                        }
                    }
                    uint16_t* qkl_u = qk_lo + u * kDnC * kDnC;
                    for (int r = 0; r < 8; ++r) {
                        const int i = r0 + r;
                        esimd::simd<float, 16> v0(0.f), v1(0.f);
                        if (i < clen) {
                            const float gci = gc_all[i];
                            v0 = qk0.template select<16, 1>(r * 16) *
                                 esimd::exp(gci - gc_all.template select<16, 1>(0));
                            v1 = qk1.template select<16, 1>(r * 16) *
                                 esimd::exp(gci - gc_all.template select<16, 1>(16));
                            v0.merge(0.f, j_lo > i);
                            v1.merge(0.f, j_hi > i);
                        }
                        esimd::simd<bf16, 16> b0 = v0, b1 = v1;
                        esimd::simd<uint16_t, 16> u0 = b0.template bit_cast_view<uint16_t>();
                        esimd::simd<uint16_t, 16> u1 = b1.template bit_cast_view<uint16_t>();
                        u0.copy_to(qkl_u + (size_t)i * kDnC);
                        u1.copy_to(qkl_u + (size_t)i * kDnC + 16);
                    }
                    esimd::barrier();  // A[32][32] complete and K^T in SLM no longer needed.

                    // 5. Invert T = (I + A)^{-1} barrier-free: thread `lid` owns 8 columns `c0..c0+7` in registers!
                    const int c0 = lid * 8;
                    esimd::simd<float, kDnC * 8> t_col(0.f);
                    for (int c = 0; c < 8; ++c) {
                        const int j = c0 + c;
                        if (j < clen) t_col[j * 8 + c] = 1.f;
                    }
                    for (int i = 1; i < clen; ++i) {
                        const esimd::simd<float, kDnC> ai =
                            esimd::slm_block_load<float, kDnC>(kPreSlmA + (uint32_t)(i * kDnC * 4));
                        esimd::simd<float, 8> acc(0.f);
                        for (int m = c0; m < i; ++m) {
                            acc += t_col.template select<8, 1>(m * 8) * ai[m];
                        }
                        if (c0 < i) {
                            t_col.template select<8, 1>(i * 8) = -acc;
                            if (i < c0 + 8) t_col[i * 8 + (i - c0)] = 1.f;
                        }
                    }
                    // Store T[32][32] row-major into kPreSlmT (each thread stores its 8 columns for every row).
                    for (int i = 0; i < kDnC; ++i) {
                        const esimd::simd<float, 8> row8 = t_col.template select<8, 1>(i * 8);
                        esimd::slm_block_store<float, 8>(kPreSlmT + (uint32_t)((i * kDnC + c0) * 4), row8);
                    }

                    // 6. Stage K_scaled = diag(beta * exp(gc)) K in VNNI B-layout into kPreSlmB (4 blocks/thread).
                    for (int u_blk = 0; u_blk < 4; ++u_blk) {
                        const int blk = lid * 4 + u_blk;
                        const int kb = blk / 8;
                        const int nb = blk % 8;
                        esimd::simd<bf16, 256> bks(bf16(0.f));
                        for (int kp = 0; kp < 8; ++kp) {
                            const int j0 = kb * 16 + 2 * kp;
                            const int j1 = j0 + 1;
                            if (j0 < clen) {
                                const float sc0 = bt_all[j0] * esimd::exp(esimd::simd<float, 1>(gc_all[j0]))[0];
                                const float* kp0 =
                                    conv + (size_t)(t0 + j0) * ch + (size_t)qk + (size_t)kh * kDnD + nb * 16;
                                bks.template select<16, 2>(kp * 32) = esimd::block_load<float, 16>(kp0) * sc0;
                            }
                            if (j1 < clen) {
                                const float sc1 = bt_all[j1] * esimd::exp(esimd::simd<float, 1>(gc_all[j1]))[0];
                                const float* kp1 =
                                    conv + (size_t)(t0 + j1) * ch + (size_t)qk + (size_t)kh * kDnD + nb * 16;
                                bks.template select<16, 2>(kp * 32 + 1) = esimd::block_load<float, 16>(kp1) * sc1;
                            }
                        }
                        esimd::slm_block_store<bf16, 256>(kPreSlmB + (uint32_t)(blk * 512), bks);
                    }
                    esimd::barrier();

                    // Load this thread's 8 rows of T[r0..r0+7, 0..31] into bf16 (ta0, ta1).
                    esimd::simd<bf16, 128> ta0(bf16(0.f)), ta1(bf16(0.f));
                    for (int r = 0; r < 8; ++r) {
                        const int i = r0 + r;
                        ta0.template select<16, 1>(r * 16) =
                            esimd::slm_block_load<float, 16>(kPreSlmT + (uint32_t)(i * kDnC * 4));
                        ta1.template select<16, 1>(r * 16) =
                            esimd::slm_block_load<float, 16>(kPreSlmT + (uint32_t)((i * kDnC + 16) * 4));
                    }

                    // W_pre[r0..r0+7, 0..127] = T[r0..r0+7, :] @ K_scaled via 16 xmx::dpas<8, 8>.
                    uint16_t* wp_u = w_pre + u * kDnC * kDnD;
                    for (int nb = 0; nb < 8; ++nb) {
                        const esimd::simd<bf16, 256> b0 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)(nb * 512));
                        const esimd::simd<bf16, 256> b1 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)((8 + nb) * 512));
                        esimd::simd<float, 128> acc(0.f);
                        acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b0, ta0);
                        acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b1, ta1);
                        for (int r = 0; r < 8; ++r) {
                            esimd::simd<bf16, 16> wb = acc.template select<16, 1>(r * 16);
                            esimd::simd<uint16_t, 16> wu = wb.template bit_cast_view<uint16_t>();
                            wu.copy_to(wp_u + (size_t)(r0 + r) * kDnD + nb * 16);
                        }
                    }
                    esimd::barrier();

                    // 7. Stage V_scaled = diag(beta) V in VNNI B-layout into kPreSlmB, then U_pre = T @ V_scaled!
                    for (int u_blk = 0; u_blk < 4; ++u_blk) {
                        const int blk = lid * 4 + u_blk;
                        const int kb = blk / 8;
                        const int nb = blk % 8;
                        esimd::simd<bf16, 256> bvs(bf16(0.f));
                        for (int kp = 0; kp < 8; ++kp) {
                            const int j0 = kb * 16 + 2 * kp;
                            const int j1 = j0 + 1;
                            if (j0 < clen) {
                                const float* vp0 =
                                    conv + (size_t)(t0 + j0) * ch + 2 * (size_t)qk + (size_t)hh * kDnD + nb * 16;
                                bvs.template select<16, 2>(kp * 32) = esimd::block_load<float, 16>(vp0) * bt_all[j0];
                            }
                            if (j1 < clen) {
                                const float* vp1 =
                                    conv + (size_t)(t0 + j1) * ch + 2 * (size_t)qk + (size_t)hh * kDnD + nb * 16;
                                bvs.template select<16, 2>(kp * 32 + 1) = esimd::block_load<float, 16>(vp1) * bt_all[j1];
                            }
                        }
                        esimd::slm_block_store<bf16, 256>(kPreSlmB + (uint32_t)(blk * 512), bvs);
                    }
                    esimd::barrier();

                    float* up_u = u_pre + u * kDnC * kDnD;
                    for (int nb = 0; nb < 8; ++nb) {
                        const esimd::simd<bf16, 256> b0 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)(nb * 512));
                        const esimd::simd<bf16, 256> b1 =
                            esimd::slm_block_load<bf16, 256>(kPreSlmB + (uint32_t)((8 + nb) * 512));
                        esimd::simd<float, 128> acc(0.f);
                        acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b0, ta0);
                        acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b1, ta1);
                        for (int r = 0; r < 8; ++r) {
                            const esimd::simd<float, 16> v = acc.template select<16, 1>(r * 16);
                            v.copy_to(up_u + (size_t)(r0 + r) * kDnD + nb * 16);
                        }
                    }
                });
        }));

        // Pass 2: ESIMD XMX inter-chunk scan (`n_v` WGs x 16 threads; each thread owns 8 rows of S in registers).
        constexpr uint32_t kSlmW = 0;                 // 8192 B (W_pre^T: 16 blocks x 512 B)
        constexpr uint32_t kSlmQ = kSlmW + 8192;      // 8192 B (Q_g^T: 16 blocks x 512 B)
        constexpr uint32_t kSlmK = kSlmQ + 8192;      // 8192 B (K_end: 16 blocks x 512 B)
        constexpr uint32_t kSlmQK = kSlmK + 8192;     // 2048 B (QK_lo^T: 4 blocks x 512 B)
        constexpr uint32_t kSlmTot = kSlmQK + 2048;   // 26624 B
        const float scale = 1.f / std::sqrt((float)kDnD);
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<DnWyScanK>(
                sycl::nd_range<1>((size_t)n_v * 16, 16),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<kSlmTot>();
                    const int hh = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    const int j0 = lid * 8;

                    // Load this thread's 8 rows of S[hh, j0..j0+7, 0..127] once into registers (64 GRF).
                    esimd::simd<float, 8 * kDnD> s_loc;
                    for (int r = 0; r < 8; ++r) {
                        const float* sp = ssm + ((size_t)hh * kDnD + j0 + r) * kDnD;
                        s_loc.template select<64, 1>(r * kDnD) = esimd::block_load<float, 64>(sp);
                        s_loc.template select<64, 1>(r * kDnD + 64) = esimd::block_load<float, 64>(sp + 64);
                    }

                    for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
                        const size_t u = (size_t)c_idx * (size_t)n_v + (size_t)hh;
                        const int t0 = c_idx * kDnC;
                        const int clen = std::min(kDnC, n - t0);
                        const uint16_t* wp_u = w_pre + u * kDnC * kDnD;
                        const uint16_t* qg_u = q_g + u * kDnC * kDnD;
                        const uint16_t* ke_u = k_end + u * kDnC * kDnD;
                        const uint16_t* qkl_u = qk_lo + u * kDnC * kDnC;
                        const float* up_u = u_pre + u * kDnC * kDnD;

                        // Cooperatively stage W_pre^T, Q_g^T, K_end, QK_lo^T in VNNI B-layout into SLM.
                        {
                            const int nb = lid / 8;
                            const int kb = lid % 8;
                            esimd::simd<uint32_t, 128> bw, bq;
                            for (int row = 0; row < 16; ++row) {
                                esimd::simd<uint16_t, 16> wr =
                                    esimd::block_load<uint16_t, 16>(wp_u + (size_t)(nb * 16 + row) * kDnD + kb * 16);
                                esimd::simd<uint16_t, 16> qr =
                                    esimd::block_load<uint16_t, 16>(qg_u + (size_t)(nb * 16 + row) * kDnD + kb * 16);
                                bw.template select<8, 16>(row) = wr.template bit_cast_view<uint32_t>();
                                bq.template select<8, 16>(row) = qr.template bit_cast_view<uint32_t>();
                            }
                            esimd::slm_block_store<uint32_t, 128>(kSlmW + (uint32_t)(lid * 512), bw);
                            esimd::slm_block_store<uint32_t, 128>(kSlmQ + (uint32_t)(lid * 512), bq);
                        }
                        {
                            const int kb = lid / 8;
                            const int nb = lid % 8;
                            esimd::simd<uint16_t, 256> bk;
                            for (int kp = 0; kp < 8; ++kp) {
                                const int r0 = kb * 16 + 2 * kp;
                                bk.template select<16, 2>(kp * 32) =
                                    esimd::block_load<uint16_t, 16>(ke_u + (size_t)r0 * kDnD + nb * 16);
                                bk.template select<16, 2>(kp * 32 + 1) =
                                    esimd::block_load<uint16_t, 16>(ke_u + (size_t)(r0 + 1) * kDnD + nb * 16);
                            }
                            esimd::slm_block_store<uint16_t, 256>(kSlmK + (uint32_t)(lid * 512), bk);
                        }
                        if (lid < 4) {
                            const int nb = lid / 2;
                            const int kb = lid % 2;
                            esimd::simd<uint32_t, 128> bqk;
                            for (int row = 0; row < 16; ++row) {
                                esimd::simd<uint16_t, 16> r =
                                    esimd::block_load<uint16_t, 16>(qkl_u + (size_t)(nb * 16 + row) * kDnC + kb * 16);
                                bqk.template select<8, 16>(row) = r.template bit_cast_view<uint32_t>();
                            }
                            esimd::slm_block_store<uint32_t, 128>(kSlmQK + (uint32_t)(lid * 512), bqk);
                        }
                        esimd::barrier();

                        // 1. WS = S_loc @ W_pre^T (8x32) and O = S_loc @ Q_g^T (8x32).
                        esimd::simd<float, 128> ws0(0.f), ws1(0.f), o0(0.f), o1(0.f);
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            esimd::simd<bf16, 128> sa;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                sa.template select<16, 1>(r * 16) = s_loc.template select<16, 1>(r * kDnD + kb * 16);
                            }
                            const esimd::simd<bf16, 256> w0 =
                                esimd::slm_block_load<bf16, 256>(kSlmW + (uint32_t)(kb * 512));
                            const esimd::simd<bf16, 256> w1 =
                                esimd::slm_block_load<bf16, 256>(kSlmW + (uint32_t)((8 + kb) * 512));
                            ws0 = xmx::dpas<8, 8, float, float, bf16, bf16>(ws0, w0, sa);
                            ws1 = xmx::dpas<8, 8, float, float, bf16, bf16>(ws1, w1, sa);

                            const esimd::simd<bf16, 256> q0 =
                                esimd::slm_block_load<bf16, 256>(kSlmQ + (uint32_t)(kb * 512));
                            const esimd::simd<bf16, 256> q1 =
                                esimd::slm_block_load<bf16, 256>(kSlmQ + (uint32_t)((8 + kb) * 512));
                            o0 = xmx::dpas<8, 8, float, float, bf16, bf16>(o0, q0, sa);
                            o1 = xmx::dpas<8, 8, float, float, bf16, bf16>(o1, q1, sa);
                        }

                        // 2. U_true = U_pre_T - WS (8x32 -> bf16; zero for i >= clen).
                        esimd::simd<float, 128> u0(0.f), u1(0.f);
                        for (int i = 0; i < clen; ++i) {
                            const esimd::simd<float, 8> up = esimd::block_load<float, 8>(up_u + (size_t)i * kDnD + j0);
                            if (i < 16) {
                                u0.template select<8, 16>(i) = up - ws0.template select<8, 16>(i);
                            } else {
                                u1.template select<8, 16>(i - 16) = up - ws1.template select<8, 16>(i - 16);
                            }
                        }
                        const esimd::simd<bf16, 128> ub0 = u0;
                        const esimd::simd<bf16, 128> ub1 = u1;

                        // 3. O += U_true @ QK_lo^T (8x32), scale and store to `normed`.
                        {
                            const esimd::simd<bf16, 256> qk00 = esimd::slm_block_load<bf16, 256>(kSlmQK);
                            const esimd::simd<bf16, 256> qk10 = esimd::slm_block_load<bf16, 256>(kSlmQK + 1024);
                            const esimd::simd<bf16, 256> qk11 = esimd::slm_block_load<bf16, 256>(kSlmQK + 1536);
                            o0 = xmx::dpas<8, 8, float, float, bf16, bf16>(o0, qk00, ub0);
                            o1 = xmx::dpas<8, 8, float, float, bf16, bf16>(o1, qk10, ub0);
                            o1 = xmx::dpas<8, 8, float, float, bf16, bf16>(o1, qk11, ub1);
                        }
                        o0 *= scale;
                        o1 *= scale;
                        for (int i = 0; i < clen; ++i) {
                            esimd::simd<float, 8> ov =
                                (i < 16) ? o0.template select<8, 16>(i) : o1.template select<8, 16>(i - 16);
                            ov.copy_to(normed + ((size_t)(t0 + i) * n_v + hh) * kDnD + j0);
                        }

                        // 4. State update: S_loc = exp(g_end) * S_loc + U_true @ K_end (8x128).
                        const float decay_end = esimd::exp(esimd::simd<float, 1>(g_end_buf[u]))[0];
                        s_loc *= decay_end;
#pragma unroll
                        for (int nb = 0; nb < 8; ++nb) {
                            esimd::simd<float, 128> st;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                st.template select<16, 1>(r * 16) = s_loc.template select<16, 1>(r * kDnD + nb * 16);
                            }
                            const esimd::simd<bf16, 256> k0 =
                                esimd::slm_block_load<bf16, 256>(kSlmK + (uint32_t)(nb * 512));
                            const esimd::simd<bf16, 256> k1 =
                                esimd::slm_block_load<bf16, 256>(kSlmK + (uint32_t)((8 + nb) * 512));
                            st = xmx::dpas<8, 8, float, float, bf16, bf16>(st, k0, ub0);
                            st = xmx::dpas<8, 8, float, float, bf16, bf16>(st, k1, ub1);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                s_loc.template select<16, 1>(r * kDnD + nb * 16) = st.template select<16, 1>(r * 16);
                            }
                        }
                        esimd::barrier();
                    }

                    // Write updated S[hh, j0..j0+7, 0..127] once back to global memory.
                    for (int r = 0; r < 8; ++r) {
                        float* sp = ssm + ((size_t)hh * kDnD + j0 + r) * kDnD;
                        const esimd::simd<float, 64> v0 = s_loc.template select<64, 1>(r * kDnD);
                        const esimd::simd<float, 64> v1 = s_loc.template select<64, 1>(r * kDnD + 64);
                        v0.copy_to(sp);
                        v1.copy_to(sp + 64);
                    }
                });
        }));

        // Pass 3: fused in-place RMSNorm + sigmoid(z) gate across `n * n_v` heads.
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<DnWyNormGateK>(
                sycl::nd_range<1>(sycl::range<1>((size_t)n * (size_t)n_v * kDnD), sycl::range<1>(kDnD)),
                [=](sycl::nd_item<1> it) {
                    const size_t g = it.get_group(0);
                    const size_t t = g / (size_t)n_v;
                    const size_t hh = g % (size_t)n_v;
                    const size_t j = it.get_local_id(0);
                    const size_t idx = (t * (size_t)n_v + hh) * kDnD + j;
                    const float ov = normed[idx];
                    const float ss = sycl::reduce_over_group(it.get_group(), ov * ov, sycl::plus<float>());
                    const float nsc = 1.f / sycl::sqrt(ss / (float)kDnD + eps);
                    const float zv = qkvz[t * (size_t)stride + (size_t)ch + hh * kDnD + j];
                    normed[idx] = ov * nsc * norm_w[j] * (1.f / (1.f + sycl::exp(-zv)));
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

#endif

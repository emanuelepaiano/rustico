// ESIMD XMX/DPAS bf16 kernels and load-time VNNI weight packers for Intel Xe2 / Battlemage (Fase 1).
//
// Layout `RepackI8` (per-row symmetric int8 in [128 k x 16 n] VNNI tiles, padded to n_pad = ceil(n/16)*16):
//   For output row `r` (tile t = r/16, lane = r%16) and input col `c` (group g = c/128, call j = (c%128)/16,
//   kin = c%16):
//     in_call = j * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1)
//     full group (g < cols/128): ((g * ntiles + t) * 2048) + in_call
//     tail (g == cols/128):      (full * ntiles * 2048) + (t * tail_calls * 256) + in_call
//
// Every cardinality M in {1, 2, 3, 4, 8} executes the same xmx::dpas<8, M> chain with the same
// K-split `KS` (chosen purely from (n_pad, cols), never from `tokens`), so every row is bit-identical
// between single-token decode (M=1) and multi-row speculative verification (M=2..8).
#include "dequant.h"
#include "rsycl.h"

#ifdef RSYCL_STUB

int rsycl_repack_i8(rsycl_ctx*, int, const void*, int8_t*, float*, int, int, const uint32_t*) { return 3; }
int rsycl_dpas_i8(rsycl_ctx*, const int8_t*, const float*, const float*, float*, int, int, int, int) { return 3; }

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
constexpr int kCallElems = kW * kKCall;   // 256
constexpr int kGroup = 128;
constexpr int kCallsPerGroup = kGroup / kKCall;  // 8
constexpr int kGroupElems = kCallsPerGroup * kCallElems;  // 2048

constexpr auto kThroughL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

inline size_t dense_i8_offset(int n_pad, int cols, int row, int col) {
    const int tiles = n_pad / kW, full = cols / kGroup;
    const int t = row / kW, lane = row % kW;
    const int g = col / kGroup, kk = col % kGroup, j = kk / kKCall, kin = kk % kKCall;
    const size_t in_call = (size_t)j * kCallElems + (size_t)(kin / 2) * 32 + (size_t)lane * 2 + (size_t)(kin & 1);
    if (g < full) return ((size_t)g * tiles + t) * kGroupElems + in_call;
    const int tail_calls = (cols % kGroup) / kKCall;
    return (size_t)full * tiles * kGroupElems + (size_t)t * tail_calls * kCallElems + in_call;
}

template <int T>
int launch_repack_i8(rsycl_ctx* c, const void* w_src, int8_t* w_dst, float* scale_dst, int rows, int cols,
                     const uint32_t* tables) {
    constexpr int WG = 256;
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int bvals = rd::block_vals(T);
    const int bbytes = rd::block_bytes(T);
    const size_t row_bytes = (size_t)(cols / bvals) * (size_t)bbytes;
    const uint8_t* wb = static_cast<const uint8_t*>(w_src);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_pad * WG), sycl::range<1>(WG)),
                           [=](sycl::nd_item<1> it) {
                               const int r = (int)it.get_group(0);
                               const int lane = (int)it.get_local_id(0);
                               if (r >= rows) {
                                   if (lane == 0) scale_dst[r] = 0.f;
                                   for (int col = lane; col < cols; col += WG) {
                                       w_dst[dense_i8_offset(n_pad, cols, r, col)] = 0;
                                   }
                                   return;
                               }
                               const uint8_t* rb = wb + (size_t)r * row_bytes;
                               float lmax = 0.f;
                               for (int col = lane; col < cols; col += WG) {
                                   const int blk = col / bvals;
                                   const uint32_t off = (uint32_t)(col - blk * bvals);
                                   const float v = rd::val<T>(rb + (size_t)blk * bbytes, tables, off);
                                   lmax = sycl::fmax(lmax, sycl::fabs(v));
                               }
                               const float amax = sycl::reduce_over_group(it.get_group(), lmax, sycl::maximum<float>());
                               const float sc = amax > 0.f ? amax / 127.f : 1.f;
                               const float inv = amax > 0.f ? 127.f / amax : 0.f;
                               if (lane == 0) scale_dst[r] = sc;
                               for (int col = lane; col < cols; col += WG) {
                                   const int blk = col / bvals;
                                   const uint32_t off = (uint32_t)(col - blk * bvals);
                                   const float v = rd::val<T>(rb + (size_t)blk * bbytes, tables, off);
                                   const float q = sycl::clamp(sycl::rint(v * inv), -127.f, 127.f);
                                   w_dst[dense_i8_offset(n_pad, cols, r, col)] = (int8_t)q;
                               }
                           });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <int M, int KS, bool STREAM>
class DpasI8Kernel;

template <int M, int KS, bool STREAM>
int launch_dpas_i8(rsycl_ctx* c, const int8_t* w, const float* scale, const float* x, float* y, int rows, int cols,
                   int mc) {
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    const int tail_calls = (cols % kGroup) / kKCall;
    constexpr int kAcc = M * kW;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<DpasI8Kernel<M, KS, STREAM>>(
                sycl::nd_range<1>((size_t)tiles * KS, KS),
                [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                    if constexpr (KS > 1) esimd::slm_init<KS * kAcc * sizeof(float)>();
                    const int t = (int)it.get_group(0);
                    const int part = (int)it.get_local_id(0);
                    const int g0 = part * groups / KS;
                    const int g1 = (part + 1) * groups / KS;

                    esimd::simd<float, kAcc> acc(0.f);
                    for (int g = g0; g < g1; ++g) {
                        // Prefetch next 128-K group (2048 B = 8 x 256 B) with zero registers held.
                        if (g + 1 < g1) {
                            const uint8_t* nb =
                                reinterpret_cast<const uint8_t*>(w) + ((size_t)(g + 1) * tiles + t) * kGroupElems;
#pragma unroll
                            for (int p = 0; p < kGroupElems / 256; ++p) {
                                const uint32_t* line = reinterpret_cast<const uint32_t*>(nb + p * 256);
                                if constexpr (STREAM) esimd::prefetch<uint32_t, 64>(line, kPastL2);
                                else esimd::prefetch<uint32_t, 64>(line, kThroughL2);
                            }
                        }
                        // Load M x 128 f32 activations (L1-resident) and widen/round to bf16 in registers.
                        esimd::simd<bf16, M * kGroup> a;
#pragma unroll
                        for (int r = 0; r < M; ++r) {
                            const int rr = (r < mc) ? r : (mc - 1);
                            const float* xp = x + (size_t)rr * cols + (size_t)g * kGroup;
                            a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(xp);
                            a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(xp + 64);
                        }
                        const size_t base = ((size_t)g * tiles + t) * kGroupElems;
#pragma unroll
                        for (int j = 0; j < kCallsPerGroup; ++j) {
                            esimd::simd<int8_t, kCallElems> raw;
                            if constexpr (STREAM) raw = esimd::block_load<int8_t, kCallElems>(w + base + j * kCallElems, kPastL2);
                            else raw = esimd::block_load<int8_t, kCallElems>(w + base + j * kCallElems);
                            const esimd::simd<float, kCallElems> wf = raw;
                            const esimd::simd<bf16, kCallElems> b = wf;
                            esimd::simd<bf16, M * kKCall> at;
#pragma unroll
                            for (int r = 0; r < M; ++r) {
                                at.template select<kKCall, 1>(r * kKCall) =
                                    a.template select<kKCall, 1>(r * kGroup + j * kKCall);
                            }
                            acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, b, at);
                        }
                    }

                    // Tail columns when cols % 128 != 0 (cols % 16 == 0): handled by the last k-split part.
                    if (tail_calls > 0 && part == KS - 1) {
                        const size_t tail_base =
                            (size_t)groups * tiles * kGroupElems + (size_t)t * tail_calls * kCallElems;
                        for (int j = 0; j < tail_calls; ++j) {
                            esimd::simd<int8_t, kCallElems> raw;
                            if constexpr (STREAM)
                                raw = esimd::block_load<int8_t, kCallElems>(w + tail_base + j * kCallElems, kPastL2);
                            else
                                raw = esimd::block_load<int8_t, kCallElems>(w + tail_base + j * kCallElems);
                            const esimd::simd<float, kCallElems> wf = raw;
                            const esimd::simd<bf16, kCallElems> b = wf;
                            esimd::simd<bf16, M * kKCall> at;
#pragma unroll
                            for (int r = 0; r < M; ++r) {
                                const int rr = (r < mc) ? r : (mc - 1);
                                const float* xp = x + (size_t)rr * cols + (size_t)groups * kGroup + j * kKCall;
                                at.template select<kKCall, 1>(r * kKCall) = esimd::block_load<float, kKCall>(xp);
                            }
                            acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, b, at);
                        }
                    }

                    const int col0 = t * kW;
                    const bool full_tile = (col0 + kW <= rows);
                    if constexpr (KS == 1) {
                        const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + col0);
#pragma unroll
                        for (int r = 0; r < M; ++r) {
                            if (r >= mc) break;
                            const esimd::simd<float, kW> out = acc.template select<kW, 1>(r * kW) * sc;
                            float* yp = y + (size_t)r * rows + col0;
                            if (full_tile) {
                                out.copy_to(yp);
                            } else {
                                for (int l = 0; l < rows - col0; ++l) yp[l] = out[l];
                            }
                        }
                    } else {
                        esimd::slm_block_store<float, kAcc>((uint32_t)(part * kAcc * sizeof(float)), acc);
                        esimd::barrier();
                        if (part < mc) {
                            const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(scale + col0);
                            for (int r = part; r < mc; r += KS) {
                                esimd::simd<float, kW> sum(0.f);
#pragma unroll
                                for (int p = 0; p < KS; ++p) {
                                    sum += esimd::slm_block_load<float, kW>(
                                        (uint32_t)((p * kAcc + r * kW) * sizeof(float)));
                                }
                                const esimd::simd<float, kW> out = sum * sc;
                                float* yp = y + (size_t)r * rows + col0;
                                if (full_tile) {
                                    out.copy_to(yp);
                                } else {
                                    for (int l = 0; l < rows - col0; ++l) yp[l] = out[l];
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

template <int M, bool STREAM>
int dispatch_ks(rsycl_ctx* c, const int8_t* w, const float* scale, const float* x, float* y, int rows, int cols,
                int mc, int ks) {
    switch (ks) {
        case 1: return launch_dpas_i8<M, 1, STREAM>(c, w, scale, x, y, rows, cols, mc);
        case 2: return launch_dpas_i8<M, 2, STREAM>(c, w, scale, x, y, rows, cols, mc);
        case 4: return launch_dpas_i8<M, 4, STREAM>(c, w, scale, x, y, rows, cols, mc);
        case 8: return launch_dpas_i8<M, 8, STREAM>(c, w, scale, x, y, rows, cols, mc);
        default: return launch_dpas_i8<M, 16, STREAM>(c, w, scale, x, y, rows, cols, mc);
    }
}

template <bool STREAM>
int dispatch_m(rsycl_ctx* c, const int8_t* w, const float* scale, const float* x, float* y, int rows, int cols,
               int mc, int ks) {
    switch (mc) {
        case 1: return dispatch_ks<1, STREAM>(c, w, scale, x, y, rows, cols, 1, ks);
        case 2: return dispatch_ks<2, STREAM>(c, w, scale, x, y, rows, cols, 2, ks);
        case 3: return dispatch_ks<3, STREAM>(c, w, scale, x, y, rows, cols, 3, ks);
        case 4: return dispatch_ks<4, STREAM>(c, w, scale, x, y, rows, cols, 4, ks);
        default: return dispatch_ks<8, STREAM>(c, w, scale, x, y, rows, cols, mc, ks);
    }
}

}  // namespace

int rsycl_repack_i8(rsycl_ctx* c, int type, const void* w_src, int8_t* w_dst, float* scale_dst, int rows, int cols,
                    const uint32_t* tables) {
    if (rows <= 0 || cols <= 0 || (cols % kKCall) != 0) return 2;
    if (type < 0 || type >= rd::N_TYPES || (cols % rd::block_vals(type)) != 0) return 2;
    switch (type) {
        case rd::F32: return launch_repack_i8<rd::F32>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::F16: return launch_repack_i8<rd::F16>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::BF16: return launch_repack_i8<rd::BF16>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::Q8_0: return launch_repack_i8<rd::Q8_0>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::Q4_K: return launch_repack_i8<rd::Q4_K>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::Q5_K: return launch_repack_i8<rd::Q5_K>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::Q6_K: return launch_repack_i8<rd::Q6_K>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ4_XS: return launch_repack_i8<rd::IQ4_XS>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ2_XXS: return launch_repack_i8<rd::IQ2_XXS>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ2_XS: return launch_repack_i8<rd::IQ2_XS>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ2_S: return launch_repack_i8<rd::IQ2_S>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ3_XXS: return launch_repack_i8<rd::IQ3_XXS>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ3_S: return launch_repack_i8<rd::IQ3_S>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ1_S: return launch_repack_i8<rd::IQ1_S>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::IQ1_M: return launch_repack_i8<rd::IQ1_M>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        case rd::Q4_0: return launch_repack_i8<rd::Q4_0>(c, w_src, w_dst, scale_dst, rows, cols, tables);
        default: return 2;
    }
}

int rsycl_dpas_i8(rsycl_ctx* c, const int8_t* w_vnni, const float* scale, const float* x, float* y, int rows,
                  int cols, int tokens, int stream_l2) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || (cols % kKCall) != 0) return 2;
    const int n_pad = ((rows + kW - 1) / kW) * kW;
    const int tiles = n_pad / kW;
    const int groups = cols / kGroup;
    // KS depends ONLY on (tiles, groups), never on `tokens`, guaranteeing bit-identity across M=1..8.
    int ks = 1;
    while (ks < 16 && tiles * ks < 512 && groups >= ks * 2) ks *= 2;
    for (int r0 = 0; r0 < tokens; r0 += 8) {
        const int mc = std::min(8, tokens - r0);
        const float* xc = x + (size_t)r0 * cols;
        float* yc = y + (size_t)r0 * rows;
        const int rc = stream_l2 ? dispatch_m<true>(c, w_vnni, scale, xc, yc, rows, cols, mc, ks)
                                 : dispatch_m<false>(c, w_vnni, scale, xc, yc, rows, cols, mc, ks);
        if (rc != 0) return rc;
    }
    return 0;
}

#endif

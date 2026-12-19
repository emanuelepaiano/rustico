// Fused MoE ESIMD XMX/DPAS bf16 kernels for Intel Xe2 / Battlemage (Fase 1, S1.4).
//
// Contiguous per-expert blob layout (`MoeW4Layout`):
//   For each expert e in [0, n_expert):
//     gu_codes  : G_h * (2 * tiles_i) * 1024 B  (tiles [0..tiles_i) = gate, [tiles_i..2*tiles_i) = up)
//     gu_scales : G_h * s_per_g * (2 * I) * 2 B (fp16; s_per_g = 1 for W4G128, 4 for W4G32)
//     dn_codes  : G_i * tiles_h * 1024 B
//     dn_scales : G_i * s_per_g * H * 2 B
//   Padded to 4 KiB per expert so every 1024 B W4 block is 1024 B aligned inside a 4 KiB buffer.
//
// Pipeline (5 launches total, matching Xenithium 1:1):
//   1. router matmul (`x -> logits`)
//   2. `rsycl_moe_route_pack`: softmax + top-k + unique active-expert bitmask table + shared `gate_inp` dot
//   3. `rsycl_moe_dpas_gu`: fused gate+up+SwiGLU for all active routed experts (L1 streaming / L2 uncached,
//      by_row_tier<1,2,4,8>) AND shared expert (slot u = max_slots, RepackI8) in ONE launch
//   4. `rsycl_moe_dpas_dn`: fused down for routed experts + shared expert in ONE launch
//   5. `rsycl_moe_combine`: weighted sum + sigmoid(gl) * shared_out -> y
//
// Every `(token, expert)` executes the same fixed K-split DPAS chain regardless of batch size `n`
// or expert row multiplicity `c`, guaranteeing bit-identity between n = 1 and n = 2..8.
#include "rsycl.h"

#ifdef RSYCL_STUB

int rsycl_repack_moe_q4_0(rsycl_ctx*, const void*, void*, int, int, int, int, int, int, size_t, size_t, size_t) {
    return 3;
}
int rsycl_moe_route_pack(rsycl_ctx*, const float*, const float*, const float*, float*, float*, void*, int, int, int,
                         int) {
    return 3;
}
int rsycl_moe_dpas_gu(rsycl_ctx*, const float*, const void*, const int8_t*, const float*, const void*, float*, float*,
                      int, int, int, int, int, int, int, size_t, size_t, size_t) {
    return 3;
}
int rsycl_moe_dpas_dn(rsycl_ctx*, const float*, const float*, const void*, const int8_t*, const float*, const void*,
                      float*, float*, int, int, int, int, int, int, int, size_t, size_t, size_t) {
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
constexpr int kCalls = kGroup / kKCall;          // 8
constexpr int kW4BlockBytes = kGroup * kW / 2;   // 1024
constexpr int kCallBytes = kW4BlockBytes / kCalls;  // 128
constexpr int kI8CallElems = kW * kKCall;        // 256
constexpr int kI8GroupElems = kCalls * kI8CallElems;  // 2048
constexpr int kMaxRouteRows = 8;
constexpr int kMaxActiveSlots = 64;              // 8 rows * 8 topk

// Routed experts are read once per step: stream through L1, bypass L2 (never thrash L2, never uncache L1).
constexpr auto kW4Stream = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

struct MoeRoutePack {
    int32_t count;
    int32_t expert[kMaxActiveSlots];
    uint32_t mask[kMaxActiveSlots];
    int32_t slot_of[kMaxActiveSlots * kMaxRouteRows];
};

static_assert(sizeof(MoeRoutePack) <= RSYCL_MOE_ROUTE_BYTES, "MoeRoutePack exceeds RSYCL_MOE_ROUTE_BYTES");

inline uint8_t q4_0_nibble(const uint8_t* row_bytes, int col) {
    const int blk = col >> 5;
    const int off = col & 31;
    const uint8_t b = row_bytes[(size_t)blk * 18 + 2 + (off & 15)];
    return (off < 16) ? (b & 15u) : (b >> 4);
}

inline uint16_t q4_0_scale_u16(const uint8_t* row_bytes, int blk) {
    const uint8_t* p = row_bytes + (size_t)blk * 18;
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

template <int M>
inline void w4_g128_accum(esimd::simd<float, M * kW>& acc, esimd::simd<uint8_t, kW4BlockBytes> raw,
                          esimd::simd<bf16, M * kGroup> a_grp, esimd::simd<float, kW> scale) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, M * kW> gsum(0.f);
#pragma unroll
    for (int j = 0; j < kCalls; ++j) {
        const esimd::simd<uint8_t, kCallBytes> bytes = raw.template select<kCallBytes, 1>(j * kCallBytes);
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
inline void w4_g32_accum(esimd::simd<float, M * kW>& acc, esimd::simd<uint8_t, kW4BlockBytes> raw,
                         esimd::simd<bf16, M * kGroup> a_grp, const sycl::half* scales_base, int total_rows,
                         int col0) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        esimd::simd<float, M * kW> gsum(0.f);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * s + jj;
            const esimd::simd<uint8_t, kCallBytes> bytes = raw.template select<kCallBytes, 1>(j * kCallBytes);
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
        const esimd::simd<float, kW> sc =
            esimd::block_load<sycl::half, kW>(scales_base + (size_t)s * total_rows + col0);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            acc.template select<kW, 1>(r * kW) += gsum.template select<kW, 1>(r * kW) * sc;
        }
    }
}

inline esimd::simd<uint8_t, kW4BlockBytes> w4_load_block(const uint8_t* wp) SYCL_ESIMD_FUNCTION {
    esimd::simd<uint8_t, kW4BlockBytes> raw;
    raw.template select<512, 1>(0) = esimd::block_load<uint8_t, 512>(wp, kW4Stream);
    raw.template select<512, 1>(512) = esimd::block_load<uint8_t, 512>(wp + 512, kW4Stream);
    return raw;
}

template <int M>
inline esimd::simd<float, M * kW> i8_group_accum(esimd::simd<float, M * kW> acc, const int8_t* w_grp,
                                                 esimd::simd<bf16, M * kGroup> a_grp) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int j = 0; j < kCalls; ++j) {
        const esimd::simd<int8_t, kI8CallElems> raw = esimd::block_load<int8_t, kI8CallElems>(w_grp + j * kI8CallElems);
        const esimd::simd<float, kI8CallElems> wf = raw;
        const esimd::simd<bf16, kI8CallElems> b = wf;
        esimd::simd<bf16, M * kKCall> at;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            at.template select<kKCall, 1>(r * kKCall) = a_grp.template select<kKCall, 1>(r * kGroup + j * kKCall);
        }
        acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, b, at);
    }
    return acc;
}

struct RowPack {
    int n;
    int row[kMaxRouteRows];
};

inline RowPack pack_mask(uint32_t mask) SYCL_ESIMD_FUNCTION {
    RowPack pk{};
    pk.n = 0;
    for (int r = 0; r < kMaxRouteRows; ++r) {
        if ((mask >> r) & 1u) pk.row[pk.n++] = r;
    }
    for (int i = pk.n; i < kMaxRouteRows; ++i) pk.row[i] = pk.n > 0 ? pk.row[pk.n - 1] : 0;
    return pk;
}

template <typename Fn>
inline void by_row_tier(int c, Fn&& fn) SYCL_ESIMD_FUNCTION {
    if (c <= 1) fn.template operator()<1>();
    else if (c <= 2) fn.template operator()<2>();
    else if (c <= 4) fn.template operator()<4>();
    else fn.template operator()<8>();
}

template <int KS, bool G32>
class MoeDpasGuK;

template <int KS, bool G32>
int launch_moe_gu(rsycl_ctx* c, const float* x, const uint8_t* blobs, const int8_t* sgu_w, const float* sgu_sc,
                  const MoeRoutePack* rt, float* h_out, float* sh_h_out, int n, int n_used, int H, int I, int SI,
                  int has_shared, size_t expert_stride, size_t gu_codes_off, size_t gu_scales_off) {
    const int max_slots = n * n_used;
    const int tiles_i = I / kW;
    const int tiles_si = has_shared ? (SI / kW) : 0;
    const int tiles = std::max(tiles_i, tiles_si);
    const int G = H / kGroup;
    const int slot_rows = max_slots + (has_shared ? 1 : 0);
    constexpr int kMaxAcc = kMaxRouteRows * kW;  // 128 floats max per item
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<MoeDpasGuK<KS, G32>>(
                sycl::nd_range<2>({(size_t)slot_rows, (size_t)tiles * 2 * KS}, {1, (size_t)(2 * KS)}),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    esimd::slm_init<2 * KS * kMaxAcc * sizeof(float)>();
                    const int u = (int)it.get_group(0);
                    const int j = (int)it.get_group(1);
                    const int lid = (int)it.get_local_id(1);
                    const int proj = lid / KS;  // 0 = gate, 1 = up
                    const int part = lid % KS;
                    const bool shared = (u == max_slots);
                    if (shared) {
                        if (j >= tiles_si) return;
                    } else {
                        if (u >= rt->count || j >= tiles_i) return;
                    }
                    const int g0 = part * G / KS;
                    const int g1 = (part + 1) * G / KS;

                    auto run_body = [&]<int KR>(const RowPack& pk, int count_rows) SYCL_ESIMD_FUNCTION {
                        constexpr int kAcc = KR * kW;
                        esimd::simd<float, kAcc> acc(0.f);
                        if (!shared) {
                            const int e = rt->expert[u];
                            const uint8_t* blob = blobs + (size_t)e * expert_stride;
                            const uint8_t* codes = blob + gu_codes_off;
                            const sycl::half* scales = reinterpret_cast<const sycl::half*>(blob + gu_scales_off);
                            const int nt = proj * tiles_i + j;
                            const int total_tiles = 2 * tiles_i;
                            const int total_rows = 2 * I;
                            for (int g = g0; g < g1; ++g) {
                                esimd::simd<bf16, KR * kGroup> a;
#pragma unroll
                                for (int r = 0; r < KR; ++r) {
                                    const float* xp = x + (size_t)pk.row[r] * H + (size_t)g * kGroup;
                                    a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(xp);
                                    a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(xp + 64);
                                }
                                const auto raw = w4_load_block(codes + ((size_t)g * total_tiles + nt) * kW4BlockBytes);
                                if constexpr (G32) {
                                    w4_g32_accum<KR>(acc, raw, a, scales + (size_t)g * 4 * total_rows, total_rows,
                                                     nt * kW);
                                } else {
                                    const esimd::simd<float, kW> sc =
                                        esimd::block_load<sycl::half, kW>(scales + (size_t)g * total_rows + nt * kW);
                                    w4_g128_accum<KR>(acc, raw, a, sc);
                                }
                            }
                        } else {
                            const int nt = proj * tiles_si + j;
                            const int total_tiles = 2 * tiles_si;
                            for (int g = g0; g < g1; ++g) {
                                esimd::simd<bf16, KR * kGroup> a;
#pragma unroll
                                for (int r = 0; r < KR; ++r) {
                                    const int rr = (r < count_rows) ? r : (count_rows - 1);
                                    const float* xp = x + (size_t)rr * H + (size_t)g * kGroup;
                                    a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(xp);
                                    a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(xp + 64);
                                }
                                const int8_t* wp = sgu_w + ((size_t)g * total_tiles + nt) * kI8GroupElems;
                                acc = i8_group_accum<KR>(acc, wp, a);
                            }
                        }
                        esimd::slm_block_store<float, kAcc>((uint32_t)(lid * kAcc * sizeof(float)), acc);
                        esimd::barrier();
                        // Reduce and apply SwiGLU per row at fixed SIMD width kW=16 (parallel across rows)
                        // so KR=1,2,4,8 execute identical SIMD16 instruction sequences and emit identical bits.
                        if (lid >= count_rows) return;
                        const esimd::simd<float, kW> sg =
                            shared ? esimd::block_load<float, kW>(sgu_sc + j * kW) : esimd::simd<float, kW>(1.f);
                        const esimd::simd<float, kW> su =
                            shared ? esimd::block_load<float, kW>(sgu_sc + SI + j * kW) : esimd::simd<float, kW>(1.f);
                        for (int r = lid; r < count_rows; r += 2 * KS) {
                            esimd::simd<float, kW> gr(0.f), ur(0.f);
#pragma unroll
                            for (int p = 0; p < KS; ++p) {
                                gr += esimd::slm_block_load<float, kW>((uint32_t)((p * kAcc + r * kW) * sizeof(float)));
                                ur += esimd::slm_block_load<float, kW>(
                                    (uint32_t)(((KS + p) * kAcc + r * kW) * sizeof(float)));
                            }
                            if (shared) {
                                gr = gr * sg;
                                ur = ur * su;
                            }
                            const esimd::simd<float, kW> row_v = (gr / (1.f + esimd::exp(-gr))) * ur;
                            if (shared) {
                                row_v.copy_to(sh_h_out + (size_t)r * SI + j * kW);
                            } else {
                                const int slot = rt->slot_of[u * kMaxRouteRows + pk.row[r]];
                                row_v.copy_to(h_out + (size_t)slot * I + j * kW);
                            }
                        }
                    };

                    if (shared) {
                        RowPack pk{};
                        by_row_tier(n, [&]<int KR>() SYCL_ESIMD_FUNCTION { run_body.template operator()<KR>(pk, n); });
                    } else {
                        const RowPack pk = pack_mask(rt->mask[u]);
                        by_row_tier(pk.n,
                                    [&]<int KR>() SYCL_ESIMD_FUNCTION { run_body.template operator()<KR>(pk, pk.n); });
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

template <int KS, bool G32>
class MoeDpasDnK;

template <int KS, bool G32>
int launch_moe_dn(rsycl_ctx* c, const float* h_in, const float* sh_h_in, const uint8_t* blobs, const int8_t* sdn_w,
                  const float* sdn_sc, const MoeRoutePack* rt, float* out, float* sh_out, int n, int n_used, int H,
                  int I, int SI, int has_shared, size_t expert_stride, size_t dn_codes_off, size_t dn_scales_off) {
    const int max_slots = n * n_used;
    const int tiles_h = H / kW;
    const int G_i = I / kGroup;
    const int G_si = has_shared ? (SI / kGroup) : 0;
    const int slot_rows = max_slots + (has_shared ? 1 : 0);
    constexpr int kMaxAcc = kMaxRouteRows * kW;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for<MoeDpasDnK<KS, G32>>(
                sycl::nd_range<2>({(size_t)slot_rows, (size_t)tiles_h * KS}, {1, (size_t)KS}),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    if constexpr (KS > 1) esimd::slm_init<KS * kMaxAcc * sizeof(float)>();
                    const int u = (int)it.get_group(0);
                    const int j = (int)it.get_group(1);
                    const int part = (int)it.get_local_id(1);
                    const bool shared = (u == max_slots);
                    if (!shared && u >= rt->count) return;

                    auto run_body = [&]<int KR>(const RowPack& pk, int count_rows) SYCL_ESIMD_FUNCTION {
                        constexpr int kAcc = KR * kW;
                        esimd::simd<float, kAcc> acc(0.f);
                        if (!shared) {
                            const int e = rt->expert[u];
                            const uint8_t* blob = blobs + (size_t)e * expert_stride;
                            const uint8_t* codes = blob + dn_codes_off;
                            const sycl::half* scales = reinterpret_cast<const sycl::half*>(blob + dn_scales_off);
                            const int g0 = part * G_i / KS;
                            const int g1 = (part + 1) * G_i / KS;
                            int slots_r[KR];
#pragma unroll
                            for (int r = 0; r < KR; ++r) slots_r[r] = rt->slot_of[u * kMaxRouteRows + pk.row[r]];
                            for (int g = g0; g < g1; ++g) {
                                esimd::simd<bf16, KR * kGroup> a;
#pragma unroll
                                for (int r = 0; r < KR; ++r) {
                                    const float* hp = h_in + (size_t)slots_r[r] * I + (size_t)g * kGroup;
                                    a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(hp);
                                    a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(hp + 64);
                                }
                                const auto raw = w4_load_block(codes + ((size_t)g * tiles_h + j) * kW4BlockBytes);
                                if constexpr (G32) {
                                    w4_g32_accum<KR>(acc, raw, a, scales + (size_t)g * 4 * H, H, j * kW);
                                } else {
                                    const esimd::simd<float, kW> sc =
                                        esimd::block_load<sycl::half, kW>(scales + (size_t)g * H + j * kW);
                                    w4_g128_accum<KR>(acc, raw, a, sc);
                                }
                            }
                        } else {
                            const int g0 = part * G_si / KS;
                            const int g1 = (part + 1) * G_si / KS;
                            for (int g = g0; g < g1; ++g) {
                                esimd::simd<bf16, KR * kGroup> a;
#pragma unroll
                                for (int r = 0; r < KR; ++r) {
                                    const int rr = (r < count_rows) ? r : (count_rows - 1);
                                    const float* hp = sh_h_in + (size_t)rr * SI + (size_t)g * kGroup;
                                    a.template select<64, 1>(r * kGroup) = esimd::block_load<float, 64>(hp);
                                    a.template select<64, 1>(r * kGroup + 64) = esimd::block_load<float, 64>(hp + 64);
                                }
                                const int8_t* wp = sdn_w + ((size_t)g * tiles_h + j) * kI8GroupElems;
                                acc = i8_group_accum<KR>(acc, wp, a);
                            }
                        }
                        if constexpr (KS > 1) {
                            esimd::slm_block_store<float, kAcc>((uint32_t)(part * kAcc * sizeof(float)), acc);
                            esimd::barrier();
                            if (part >= count_rows) return;
                            const esimd::simd<float, kW> sc =
                                shared ? esimd::block_load<float, kW>(sdn_sc + j * kW) : esimd::simd<float, kW>(1.f);
                            for (int r = part; r < count_rows; r += KS) {
                                esimd::simd<float, kW> row_v(0.f);
#pragma unroll
                                for (int p = 0; p < KS; ++p) {
                                    row_v += esimd::slm_block_load<float, kW>(
                                        (uint32_t)((p * kAcc + r * kW) * sizeof(float)));
                                }
                                if (shared) {
                                    row_v = row_v * sc;
                                    row_v.copy_to(sh_out + (size_t)r * H + j * kW);
                                } else {
                                    const int slot = rt->slot_of[u * kMaxRouteRows + pk.row[r]];
                                    row_v.copy_to(out + (size_t)slot * H + j * kW);
                                }
                            }
                        } else if (shared) {
                            const esimd::simd<float, kW> sc = esimd::block_load<float, kW>(sdn_sc + j * kW);
#pragma unroll
                            for (int r = 0; r < KR; ++r) {
                                if (r >= count_rows) break;
                                const esimd::simd<float, kW> row_v = acc.template select<kW, 1>(r * kW) * sc;
                                row_v.copy_to(sh_out + (size_t)r * H + j * kW);
                            }
                        } else {
#pragma unroll
                            for (int r = 0; r < KR; ++r) {
                                if (r >= count_rows) break;
                                const int slot = rt->slot_of[u * kMaxRouteRows + pk.row[r]];
                                const esimd::simd<float, kW> row_v = acc.template select<kW, 1>(r * kW);
                                row_v.copy_to(out + (size_t)slot * H + j * kW);
                            }
                        }
                    };

                    if (shared) {
                        RowPack pk{};
                        by_row_tier(n, [&]<int KR>() SYCL_ESIMD_FUNCTION { run_body.template operator()<KR>(pk, n); });
                    } else {
                        const RowPack pk = pack_mask(rt->mask[u]);
                        by_row_tier(pk.n,
                                    [&]<int KR>() SYCL_ESIMD_FUNCTION { run_body.template operator()<KR>(pk, pk.n); });
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

// Repacks one stacked Q4_0 expert matrix (`n_expert` slices of `rows x cols`) into the contiguous
// per-expert W4 blob array (`dst_tile_off` selects gate vs up inside `gu_codes`/`gu_scales`; 0 for down).
int rsycl_repack_moe_q4_0(rsycl_ctx* c, const void* src_q4_0, void* dst_blobs, int n_expert, int rows, int cols,
                          int dst_total_rows, int dst_row_off, int g32, size_t expert_stride, size_t codes_off,
                          size_t scales_off) {
    if (n_expert <= 0 || rows <= 0 || cols <= 0 || (rows % kW) != 0 || (cols % kGroup) != 0 ||
        (dst_total_rows % kW) != 0 || (dst_row_off % kW) != 0)
        return 2;
    const int tiles = rows / kW;
    const int dst_tiles = dst_total_rows / kW;
    const int dst_tile_off = dst_row_off / kW;
    const int groups = cols / kGroup;
    const size_t src_row_bytes = (size_t)(cols / 32) * 18;
    const size_t src_expert_bytes = (size_t)rows * src_row_bytes;
    const uint8_t* sb = static_cast<const uint8_t*>(src_q4_0);
    uint8_t* db = static_cast<uint8_t*>(dst_blobs);
    const size_t total_blocks = (size_t)n_expert * (size_t)groups * (size_t)tiles;
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            // One work-group of 64 threads per (expert, group, tile): each thread packs 16 lanes of one kp pair.
            h.parallel_for(sycl::nd_range<1>(total_blocks * 64, 64), [=](sycl::nd_item<1> it) {
                const size_t blk_id = it.get_group(0);
                const int kp = (int)it.get_local_id(0);  // 0..63
                const int t = (int)(blk_id % (size_t)tiles);
                const size_t rem = blk_id / (size_t)tiles;
                const int g = (int)(rem % (size_t)groups);
                const int e = (int)(rem / (size_t)groups);
                const uint8_t* e_src = sb + (size_t)e * src_expert_bytes;
                uint8_t* e_dst = db + (size_t)e * expert_stride;
                uint8_t* out_codes = e_dst + codes_off + ((size_t)g * dst_tiles + dst_tile_off + t) * kW4BlockBytes;
                const int k_even = g * kGroup + 2 * kp;
                for (int lane = 0; lane < kW; ++lane) {
                    const uint8_t* row_p = e_src + (size_t)(t * kW + lane) * src_row_bytes;
                    const uint8_t lo = q4_0_nibble(row_p, k_even);
                    const uint8_t hi = q4_0_nibble(row_p, k_even + 1);
                    out_codes[kp * kW + lane] = (uint8_t)(lo | (hi << 4));
                }
                // Scales: threads 0..15 write the 16 column scales for this (g, t).
                if (kp < kW) {
                    const int lane = kp;
                    const uint8_t* row_p = e_src + (size_t)(t * kW + lane) * src_row_bytes;
                    uint16_t* out_sc = reinterpret_cast<uint16_t*>(e_dst + scales_off);
                    if (g32) {
                        for (int s = 0; s < 4; ++s) {
                            out_sc[((size_t)g * 4 + s) * dst_total_rows + dst_row_off + t * kW + lane] =
                                q4_0_scale_u16(row_p, g * 4 + s);
                        }
                    } else {
                        out_sc[(size_t)g * dst_total_rows + dst_row_off + t * kW + lane] =
                            q4_0_scale_u16(row_p, g * 4);
                    }
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// Parallel sub-group softmax + top-k + unique active-expert packing (+ optional shared `gate_inp` f32 dot).
// Each token t in [0, n) runs on its own 16-lane sub-group in parallel with ZERO work-group barriers
// during softmax/top-k/dot, keeping probabilities in registers (`n_expert <= 256`: 16 floats/lane) and
// synchronizing once before lane 0 packs `rt` using an SLM lookup table (O(n * n_used), ~3-4 us total).
int rsycl_moe_route_pack(rsycl_ctx* c, const float* logits, const float* x, const float* shared_gate_w, float* wts,
                         float* gl, void* route_buf, int n_expert, int n_used, int n_embd, int n) {
    if (n <= 0 || n > kMaxRouteRows || n_expert <= 0 || n_expert > 1024 || n * n_used > kMaxActiveSlots) return 2;
    constexpr int SG = 16;
    const int wg_size = n * SG;
    MoeRoutePack* rt = static_cast<MoeRoutePack*>(route_buf);
    try {
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> sel_ids(sycl::range<1>(kMaxActiveSlots), h);
            sycl::local_accessor<int16_t, 1> exp_to_u(sycl::range<1>(1024), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t)wg_size), sycl::range<1>((size_t)wg_size)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto grp = it.get_group();
                    auto sg = it.get_sub_group();
                    const int gid = (int)it.get_local_id(0);
                    const int t = gid / SG;
                    const int lane = gid % SG;
                    const size_t base = (size_t)t * (size_t)n_expert;

                    // Clear SLM map in parallel while keeping register footprint tiny.
                    for (int i = gid; i < n_expert; i += wg_size) exp_to_u[i] = -1;

                    // Fast path (`n_expert <= 256`, Qwen4 = 256): keep all 16 logits/probs per lane in registers.
                    if (n_expert <= 256) {
                        float vals[16];
                        float m = -3.4e38f;
                        const int chunks = (n_expert + SG - 1) / SG;
                        for (int j = 0; j < chunks; ++j) {
                            const int idx = j * SG + lane;
                            const float v = (idx < n_expert) ? logits[base + idx] : -3.4e38f;
                            vals[j] = v;
                            if (idx < n_expert) m = sycl::fmax(m, v);
                        }
                        m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                        float sum = 0.f;
                        for (int j = 0; j < chunks; ++j) {
                            const int idx = j * SG + lane;
                            if (idx < n_expert) {
                                const float e = sycl::exp(vals[j] - m);
                                vals[j] = e;
                                sum += e;
                            } else {
                                vals[j] = -1.f;
                            }
                        }
                        const float inv = 1.f / sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                        for (int j = 0; j < chunks; ++j) {
                            if (j * SG + lane < n_expert) vals[j] *= inv;
                        }
                        float total = 0.f;
                        float my_wt = 0.f;
                        for (int k = 0; k < n_used; ++k) {
                            float bv = -2.f;
                            uint32_t bi = 0xFFFFFFFFu;
                            for (int j = 0; j < chunks; ++j) {
                                const uint32_t idx = (uint32_t)(j * SG + lane);
                                if (vals[j] > bv) {
                                    bv = vals[j];
                                    bi = idx;
                                }
                            }
                            // Sub-group argmax (ties to lowest index) via 4 shuffle steps (no SLM, no barrier).
#pragma unroll
                            for (uint32_t off = SG / 2; off > 0; off >>= 1) {
                                const float ov = sycl::shift_group_left(sg, bv, off);
                                const uint32_t oi = sycl::shift_group_left(sg, bi, off);
                                if (ov > bv || (ov == bv && oi < bi)) {
                                    bv = ov;
                                    bi = oi;
                                }
                            }
                            const float win_v = sycl::group_broadcast(sg, bv, 0);
                            const uint32_t win_i = sycl::group_broadcast(sg, bi, 0);
                            if (lane == 0) sel_ids[t * n_used + k] = win_i;
                            if (lane == k) my_wt = win_v;
                            total += win_v;
                            if ((int)(win_i % SG) == lane) vals[win_i / SG] = -1.f;
                        }
                        if (lane < n_used) wts[t * n_used + lane] = my_wt / sycl::fmax(total, 1.f / 16384.f);
                    } else {
                        // General fallback for 256 < n_expert <= 1024 (up to 64 values/lane).
                        float vals[64];
                        float m = -3.4e38f;
                        const int chunks = (n_expert + SG - 1) / SG;
                        for (int j = 0; j < chunks; ++j) {
                            const int idx = j * SG + lane;
                            const float v = (idx < n_expert) ? logits[base + idx] : -3.4e38f;
                            vals[j] = v;
                            if (idx < n_expert) m = sycl::fmax(m, v);
                        }
                        m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                        float sum = 0.f;
                        for (int j = 0; j < chunks; ++j) {
                            const int idx = j * SG + lane;
                            if (idx < n_expert) {
                                const float e = sycl::exp(vals[j] - m);
                                vals[j] = e;
                                sum += e;
                            } else {
                                vals[j] = -1.f;
                            }
                        }
                        const float inv = 1.f / sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                        for (int j = 0; j < chunks; ++j) {
                            if (j * SG + lane < n_expert) vals[j] *= inv;
                        }
                        float total = 0.f;
                        float my_wt = 0.f;
                        for (int k = 0; k < n_used; ++k) {
                            float bv = -2.f;
                            uint32_t bi = 0xFFFFFFFFu;
                            for (int j = 0; j < chunks; ++j) {
                                const uint32_t idx = (uint32_t)(j * SG + lane);
                                if (vals[j] > bv) {
                                    bv = vals[j];
                                    bi = idx;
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
                            const float win_v = sycl::group_broadcast(sg, bv, 0);
                            const uint32_t win_i = sycl::group_broadcast(sg, bi, 0);
                            if (lane == 0) sel_ids[t * n_used + k] = win_i;
                            if (lane == k) my_wt = win_v;
                            total += win_v;
                            if ((int)(win_i % SG) == lane) vals[win_i / SG] = -1.f;
                        }
                        if (lane < n_used) wts[t * n_used + lane] = my_wt / sycl::fmax(total, 1.f / 16384.f);
                    }

                    // Shared expert scalar gate dot product `gl[t] = dot(shared_gate_w, x[t])` in parallel per token.
                    if (shared_gate_w) {
                        const float* xt = x + (size_t)t * n_embd;
                        float acc = 0.f;
                        if ((n_embd & 3) == 0) {
                            const int n4 = n_embd >> 2;
                            const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(shared_gate_w);
                            const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(xt);
                            for (int i = lane; i < n4; i += SG) {
                                const sycl::float4 a = w4[i];
                                const sycl::float4 b = x4[i];
                                acc += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
                            }
                        } else {
                            for (int i = lane; i < n_embd; i += SG) acc += shared_gate_w[i] * xt[i];
                        }
                        const float dot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) gl[t] = dot;
                    }

                    // Single work-group barrier before lane 0 packs unique experts via O(1) SLM map.
                    sycl::group_barrier(grp);
                    if (gid == 0) {
                        int cnt = 0;
                        for (int tt = 0; tt < n; ++tt) {
                            for (int k = 0; k < n_used; ++k) {
                                const int slot = tt * n_used + k;
                                const int e = (int)sel_ids[slot];
                                int u = (int)exp_to_u[e];
                                if (u < 0) {
                                    u = cnt++;
                                    exp_to_u[e] = (int16_t)u;
                                    rt->expert[u] = e;
                                    rt->mask[u] = 0u;
                                }
                                rt->mask[u] |= (1u << tt);
                                rt->slot_of[u * kMaxRouteRows + tt] = slot;
                            }
                        }
                        rt->count = cnt;
                    }
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_moe_dpas_gu(rsycl_ctx* c, const float* x, const void* blobs, const int8_t* sgu_w, const float* sgu_sc,
                      const void* route_buf, float* h_out, float* sh_h_out, int n, int n_used, int H, int I, int SI,
                      int has_shared, int g32, size_t expert_stride, size_t gu_codes_off, size_t gu_scales_off) {
    if (n <= 0 || n > kMaxRouteRows || (H % kGroup) != 0 || (I % kW) != 0) return 2;
    if (has_shared && (SI % kW) != 0) return 2;
    const int G = H / kGroup;
    const int ks = (G % 8 == 0) ? 8 : ((G % 4 == 0) ? 4 : ((G % 2 == 0) ? 2 : 1));
    const auto* bp = static_cast<const uint8_t*>(blobs);
    const auto* rt = static_cast<const MoeRoutePack*>(route_buf);
    if (g32) {
        switch (ks) {
            case 8:
                return launch_moe_gu<8, true>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                              has_shared, expert_stride, gu_codes_off, gu_scales_off);
            case 4:
                return launch_moe_gu<4, true>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                              has_shared, expert_stride, gu_codes_off, gu_scales_off);
            case 2:
                return launch_moe_gu<2, true>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                              has_shared, expert_stride, gu_codes_off, gu_scales_off);
            default:
                return launch_moe_gu<1, true>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                              has_shared, expert_stride, gu_codes_off, gu_scales_off);
        }
    } else {
        switch (ks) {
            case 8:
                return launch_moe_gu<8, false>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                               has_shared, expert_stride, gu_codes_off, gu_scales_off);
            case 4:
                return launch_moe_gu<4, false>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                               has_shared, expert_stride, gu_codes_off, gu_scales_off);
            case 2:
                return launch_moe_gu<2, false>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                               has_shared, expert_stride, gu_codes_off, gu_scales_off);
            default:
                return launch_moe_gu<1, false>(c, x, bp, sgu_w, sgu_sc, rt, h_out, sh_h_out, n, n_used, H, I, SI,
                                               has_shared, expert_stride, gu_codes_off, gu_scales_off);
        }
    }
}

int rsycl_moe_dpas_dn(rsycl_ctx* c, const float* h_in, const float* sh_h_in, const void* blobs, const int8_t* sdn_w,
                      const float* sdn_sc, const void* route_buf, float* out, float* sh_out, int n, int n_used, int H,
                      int I, int SI, int has_shared, int g32, size_t expert_stride, size_t dn_codes_off,
                      size_t dn_scales_off) {
    if (n <= 0 || n > kMaxRouteRows || (H % kW) != 0 || (I % kGroup) != 0) return 2;
    if (has_shared && (SI % kGroup) != 0) return 2;
    const int G_i = I / kGroup;
    const int G_si = has_shared ? (SI / kGroup) : G_i;
    const int ks = ((G_i % 2 == 0) && (G_si % 2 == 0)) ? 2 : 1;
    const auto* bp = static_cast<const uint8_t*>(blobs);
    const auto* rt = static_cast<const MoeRoutePack*>(route_buf);
    if (g32) {
        return ks == 2
                   ? launch_moe_dn<2, true>(c, h_in, sh_h_in, bp, sdn_w, sdn_sc, rt, out, sh_out, n, n_used, H, I, SI,
                                            has_shared, expert_stride, dn_codes_off, dn_scales_off)
                   : launch_moe_dn<1, true>(c, h_in, sh_h_in, bp, sdn_w, sdn_sc, rt, out, sh_out, n, n_used, H, I, SI,
                                            has_shared, expert_stride, dn_codes_off, dn_scales_off);
    } else {
        return ks == 2
                   ? launch_moe_dn<2, false>(c, h_in, sh_h_in, bp, sdn_w, sdn_sc, rt, out, sh_out, n, n_used, H, I, SI,
                                             has_shared, expert_stride, dn_codes_off, dn_scales_off)
                   : launch_moe_dn<1, false>(c, h_in, sh_h_in, bp, sdn_w, sdn_sc, rt, out, sh_out, n, n_used, H, I, SI,
                                             has_shared, expert_stride, dn_codes_off, dn_scales_off);
    }
}

#endif

// NemoChonk's latent experts on the device: MXFP4 weights as in the GGUF (one E8M0 scale byte,
// 16 bytes of nibbles; byte j holds values j and j + 16), activations in Q8_0 (32 int8, one
// scale), integer dot products with dp4a as in rsycl.cpp. Same numerics as
// rustico-cpu/src/kernels/mxfp4.rs up to the order of the float sums and the device's tanh.
// No host stub: with RSYCL_STUB the function returns 3.
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_mxfp4_experts(rsycl_ctx*, const void*, const void*, int, int, const uint32_t*, int, int, const float*,
                        float*, void*, float) {
    return 3;
}
int rsycl_mxfp4_experts_grouped(rsycl_ctx*, const void*, const void*, int, int, const uint32_t*, int, int, int,
                                const float*, float*, void*, float) {
    return 3;
}
#else

#include "ctx.h"

namespace {

constexpr int SG = 16, BLOCK = 32, BYTES = 17;

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int c, int a, int b, bool sat) __attribute__((const));
inline int dp4a(int a, int b, int c) { return __builtin_IB_dp4a_ss(c, a, b, false); }
#else
inline int dp4a(int a, int b, int c) {
    for (int k = 0; k < 4; k++) c += (int)(int8_t)(a >> (8 * k)) * (int)(int8_t)(b >> (8 * k));
    return c;
}
#endif

// Four E2M1 codes (one per byte, 0..15) to twice their values, as int8 in the same bytes.
inline uint32_t values(uint32_t codes) {
    const uint32_t m = codes & 0x07070707u;                      // magnitude code 0..7
    const uint32_t ge5 = (((m + 0x03030303u) & 0x08080808u) >> 3) * 0xFFu;
    const uint32_t eq7 = ((m + 0x01010101u) & 0x08080808u) >> 2;  // 2 where m == 7
    const uint32_t mag = m + (m & 0x03030303u & ge5) + eq7;       // 0 1 2 3 4 6 8 12
    const uint32_t nz = ((mag + 0x7F7F7F7Fu) & 0x80808080u) >> 7;
    // negate where the sign bit is set and the value is not zero: no carry between bytes
    const uint32_t neg = (((codes >> 3) & 0x01010101u) & nz) * 0xFFu;
    return (mag ^ neg) + (neg & 0x01010101u);
}

inline float half_scale(uint8_t e) {
    return sycl::bit_cast<float>(e < 2 ? 0x00200000u << e : (uint32_t)(e - 1) << 23);
}

// Dot product of one MXFP4 block with 32 int8 activations. A block starts at any byte: its 17 bytes
// always fall within five aligned words, which load as one message where byte loads take sixteen.
inline float block_dot(const uint8_t* w, const int* q, float d) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(w);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(at & ~(uintptr_t)3);
    const uint32_t shift = 8 * (uint32_t)(at & 3);
    const uint32_t v[5] = {p[0], p[1], p[2], p[3], p[4]};
    const int x[8] = {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        // in two steps: together they can reach 32
        const uint32_t b = ((v[i] >> shift) >> 8) | (v[i + 1] << (24 - shift));
        sum = dp4a((int)values(b & 0x0F0F0F0Fu), x[i], sum);
        sum = dp4a((int)values((b >> 4) & 0x0F0F0F0Fu), x[4 + i], sum);
    }
    return (float)sum * (half_scale((uint8_t)(v[0] >> shift)) * d);
}

// Q8_0 of `n` blocks of 32 values.
sycl::event quantize(sycl::queue& q, const float* x, int8_t* qs, float* d, int n) {
    return q.parallel_for(sycl::nd_range<1>((size_t)n * SG, SG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int b = (int)it.get_group(0), l = (int)it.get_local_id(0);
        const float v0 = x[b * BLOCK + l], v1 = x[b * BLOCK + SG + l];
        const float amax = sycl::reduce_over_group(it.get_group(), sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                                   sycl::maximum<float>());
        const float scale = (float)sycl::half(amax / 127.0f);
        // a scale that rounds to zero zeroes the block
        const float id = scale == 0.0f ? 0.0f : 127.0f / amax;
        qs[b * BLOCK + l] = scale == 0.0f ? 0 : (int8_t)sycl::rint(v0 * id);
        qs[b * BLOCK + SG + l] = scale == 0.0f ? 0 : (int8_t)sycl::rint(v1 * id);
        if (l == 0) d[b] = scale;
    });
}

// Row r of the expert of pair p against a q8 vector, for every pair and row. `pairs` holds (expert,
// token); the up projection reads the token's vector, the down one the pair's own.
template <class Act>
sycl::event matvec(sycl::queue& q, const uint8_t* w, const uint32_t* pairs, int n, int rows, int blocks,
                   const int8_t* qs, const float* d, bool per_pair, float* y, Act act) {
    const size_t row_bytes = (size_t)blocks * BYTES;
    return q.parallel_for(sycl::nd_range<1>((size_t)n * rows * SG, SG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t g = it.get_group(0);
        const int p = (int)(g / rows), r = (int)(g % rows), lane = (int)it.get_local_id(0);
        const uint8_t* row = w + ((size_t)pairs[2 * p] * rows + r) * row_bytes;
        const int x0 = (per_pair ? p : (int)pairs[2 * p + 1]) * blocks;
        float acc = 0.0f;
        for (int b = lane; b < blocks; b += SG) {
            const int xb = x0 + b;
            const float db = d[xb];
            if (db == 0.0f) continue;
            acc += block_dot(row + (size_t)b * BYTES, reinterpret_cast<const int*>(qs + (size_t)xb * BLOCK), db);
        }
        const float s = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (lane == 0) y[(size_t)p * rows + r] = act(s);
    });
}

// Grouped multi-token MXFP4 matvec: each group packs 18 u32s:
//   [expert, count (1..=8), tok0..tok7, p0..p7]
// Decodes each 17-byte MXFP4 weight block ONCE and multiplies it against all `count` tokens in
// registers, cutting VRAM bandwidth and weight decode work by up to 8x in prefill/verify.
template <class Act>
sycl::event matvec_grouped(sycl::queue& q, const uint8_t* w, const uint32_t* groups, int n_groups, int rows,
                           int blocks, const int8_t* qs, const float* d, bool per_pair, float* y, Act act) {
    const size_t row_bytes = (size_t)blocks * BYTES;
    return q.parallel_for(sycl::nd_range<1>((size_t)n_groups * rows * SG, SG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t g = it.get_group(0);
        const int gi = (int)(g / rows), r = (int)(g % rows), lane = (int)it.get_local_id(0);
        const uint32_t* grp = groups + (size_t)gi * 18;
        const uint32_t expert = grp[0];
        const int cnt = (int)grp[1];
        uint32_t x_ids[8], p_ids[8];
        for (int k = 0; k < cnt; k++) {
            x_ids[k] = per_pair ? grp[10 + k] : grp[2 + k];
            p_ids[k] = grp[10 + k];
        }
        const uint8_t* row = w + ((size_t)expert * rows + r) * row_bytes;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = lane; b < blocks; b += SG) {
            bool any_nz = false;
            for (int k = 0; k < cnt; k++) {
                any_nz |= (d[(int)x_ids[k] * blocks + b] != 0.0f);
            }
            if (!any_nz) continue;
            const uint8_t* wb = row + (size_t)b * BYTES;
            const uintptr_t at = reinterpret_cast<uintptr_t>(wb);
            const uint32_t* p = reinterpret_cast<const uint32_t*>(at & ~(uintptr_t)3);
            const uint32_t shift = 8 * (uint32_t)(at & 3);
            const uint32_t v[5] = {p[0], p[1], p[2], p[3], p[4]};
            const float hs = half_scale((uint8_t)(v[0] >> shift));
            int wlo[4], whi[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t bytes = ((v[i] >> shift) >> 8) | (v[i + 1] << (24 - shift));
                wlo[i] = (int)values(bytes & 0x0F0F0F0Fu);
                whi[i] = (int)values((bytes >> 4) & 0x0F0F0F0Fu);
            }
            for (int k = 0; k < cnt; k++) {
                const int xb = (int)x_ids[k] * blocks + b;
                const int* qk = reinterpret_cast<const int*>(qs + (size_t)xb * BLOCK);
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    sum = dp4a(wlo[i], qk[i], sum);
                    sum = dp4a(whi[i], qk[4 + i], sum);
                }
                acc[k] += (float)sum * (hs * d[xb]);
            }
        }
        for (int k = 0; k < cnt; k++) {
            const float s = sycl::reduce_over_group(it.get_group(), acc[k], sycl::plus<float>());
            if (lane == 0) y[(size_t)p_ids[k] * rows + r] = act(s);
        }
    });
}

}  // namespace

int rsycl_mxfp4_experts(rsycl_ctx* c, const void* up, const void* down, int latent, int hidden, const uint32_t* pairs,
                        int n, int tokens, const float* x, float* out, void* scratch, float limit) {
    if (n < 1 || tokens < 1) return 2;
    const int bl = latent / BLOCK, bh = hidden / BLOCK;
    // scratch: h (f32, n x hidden), scales of x and h, then their int8 values
    float* h = static_cast<float*>(scratch);
    float* xd = h + (size_t)n * hidden;
    float* hd = xd + (size_t)tokens * bl;
    int8_t* xq = reinterpret_cast<int8_t*>(hd + (size_t)n * bh);
    int8_t* hq = xq + (size_t)tokens * bl * BLOCK;
    try {
        rsycl_rec(c, quantize(c->q, x, xq, xd, tokens * bl));
        rsycl_rec(c, matvec(c->q, static_cast<const uint8_t*>(up), pairs, n, hidden, bl, xq, xd, false, h,
                            [=](float v) {
            if (v <= 0.0f) return 0.0f;
            const float s = limit > 0.0f ? limit * sycl::tanh(v / limit) : v;
            return s * s;
        }));
        rsycl_rec(c, quantize(c->q, h, hq, hd, n * bh));
        rsycl_rec(c, matvec(c->q, static_cast<const uint8_t*>(down), pairs, n, latent, bh, hq, hd, true, out,
                            [](float v) { return v; }));
    } catch (...) {
        return 1;
    }
    return 0;
}

int rsycl_mxfp4_experts_grouped(rsycl_ctx* c, const void* up, const void* down, int latent, int hidden,
                                const uint32_t* groups, int n_groups, int n, int tokens, const float* x, float* out,
                                void* scratch, float limit) {
    if (n < 1 || n_groups < 1 || tokens < 1) return 2;
    const int bl = latent / BLOCK, bh = hidden / BLOCK;
    float* h = static_cast<float*>(scratch);
    float* xd = h + (size_t)n * hidden;
    float* hd = xd + (size_t)tokens * bl;
    int8_t* xq = reinterpret_cast<int8_t*>(hd + (size_t)n * bh);
    int8_t* hq = xq + (size_t)tokens * bl * BLOCK;
    try {
        rsycl_rec(c, quantize(c->q, x, xq, xd, tokens * bl));
        rsycl_rec(c, matvec_grouped(c->q, static_cast<const uint8_t*>(up), groups, n_groups, hidden, bl, xq, xd, false,
                                    h, [=](float v) {
            if (v <= 0.0f) return 0.0f;
            const float s = limit > 0.0f ? limit * sycl::tanh(v / limit) : v;
            return s * s;
        }));
        rsycl_rec(c, quantize(c->q, h, hq, hd, n * bh));
        rsycl_rec(c, matvec_grouped(c->q, static_cast<const uint8_t*>(down), groups, n_groups, latent, bh, hq, hd, true,
                                    out, [](float v) { return v; }));
    } catch (...) {
        return 1;
    }
    return 0;
}
#endif

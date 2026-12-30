// Intel Xe2 ESIMD MXFP4 latent-expert kernels for NemoChonk (batch-1 decode: latent=768, hidden=4096).
//
// Adapts the MXFP4->FP16 register bit-trick from `wiesion/NemoChonkXe2` (Apache-2.0,
// `src/kernels/mxfp4_expert_esimd.hpp`) to rustico's native GGUF MXFP4 layout (17 contiguous bytes
// per 32-element block: `[u8 scale, 16 nibble bytes]` where byte `j` packs element `j` in low
// nibble and `j + 16` in high nibble):
//   - Code `c` (sign bit 3, magnitude bits 0..2) placed as FP16 `((c & 7) << 9) | ((c & 8) << 12)`
//     equals `value(c) * 2^-14` exactly (including the 0.5 subnormal).
//   - Block scale `2^(s - 127)` combined with `2^14` is `bit_cast<float>((uint32_t(s) + 14) << 23)`.
//   - Eliminates both Q8 activation quantize passes (4 kernel launches -> 2 ESIMD launches per layer),
//     uses Xe2 2x-rate FP16 FMAs, and skips all-zero ReLU^2 blocks in Stage 2 (`down`).
#include "rsycl.h"

#ifdef RSYCL_STUB
int rsycl_mxfp4_experts_esimd(rsycl_ctx*, const void*, const void*, int, int, const uint32_t*, int, const float*,
                              float*, void*, float) {
    return 3;
}
#else

#include <sycl/ext/intel/esimd.hpp>
#include "ctx.h"

namespace {
namespace esimd = sycl::ext::intel::esimd;

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kBlock = 32;
constexpr int kBlkBytes = 17;
constexpr int kBl = kLatent / kBlock;   // 24
constexpr int kBh = kHidden / kBlock;   // 128
constexpr int kUpRowBytes = kBl * kBlkBytes;    // 408
constexpr int kDownRowBytes = kBh * kBlkBytes;  // 2176

ESIMD_INLINE esimd::simd<float, 16> mxfp4_gguf_blk_dot_w(uint8_t sc, esimd::simd<uint32_t, 4> w,
                                                        esimd::simd<sycl::half, 16> xlo,
                                                        esimd::simd<sycl::half, 16> xhi) {
    esimd::simd<uint8_t, 16> nib = w.template bit_cast_view<uint8_t>().read();
    esimd::simd<uint16_t, 16> b = nib;
    esimd::simd<uint16_t, 16> lo = ((b & 0x7) << 9) | ((b & 0x8) << 12);
    esimd::simd<uint16_t, 16> hi = ((b & 0x70) << 5) | ((b & 0x80) << 8);
    esimd::simd<sycl::half, 16> ph =
        lo.template bit_cast_view<sycl::half>().read() * xlo + hi.template bit_cast_view<sycl::half>().read() * xhi;
    esimd::simd<float, 16> pf = ph;
    const uint32_t s32 = (uint32_t(sc) + 14u) << 23;
    const float scale = sycl::bit_cast<float>(s32);
    return pf * scale;
}

// Single 17-byte GGUF MXFP4 block at arbitrary byte alignment: reads 5 aligned u32 words.
ESIMD_INLINE esimd::simd<float, 16> mxfp4_gguf_blk_dot(const uint8_t* blk, esimd::simd<sycl::half, 16> xlo,
                                                      esimd::simd<sycl::half, 16> xhi) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(blk);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(at & ~uintptr_t(3));
    const uint32_t shift = 8u * uint32_t(at & 3u);
    const uint32_t rshift = 24u - shift;
    esimd::simd<uint32_t, 4> v = esimd::block_load<uint32_t, 4>(p, esimd::element_aligned);
    const uint32_t v4 = p[4];
    const uint8_t sc = static_cast<uint8_t>(v[0] >> shift);
    esimd::simd<uint32_t, 4> w;
    w[0] = ((v[0] >> shift) >> 8) | (v[1] << rshift);
    w[1] = ((v[1] >> shift) >> 8) | (v[2] << rshift);
    w[2] = ((v[2] >> shift) >> 8) | (v[3] << rshift);
    w[3] = ((v[3] >> shift) >> 8) | (v4 << rshift);
    return mxfp4_gguf_blk_dot_w(sc, w, xlo, xhi);
}

// Four contiguous 17-byte GGUF MXFP4 blocks (68 bytes = 17 u32 words, 4-byte aligned).
ESIMD_INLINE esimd::simd<float, 16> mxfp4_gguf_4blk_dot(const uint32_t* g, esimd::simd<sycl::half, 128> xh) {
    esimd::simd<uint32_t, 16> raw = esimd::block_load<uint32_t, 16>(g, esimd::element_aligned);
    const uint32_t tail = g[16];
    esimd::simd<uint32_t, 4> w;

    // Block 0 (bytes 0..16)
    w[0] = (raw[0] >> 8) | (raw[1] << 24);
    w[1] = (raw[1] >> 8) | (raw[2] << 24);
    w[2] = (raw[2] >> 8) | (raw[3] << 24);
    w[3] = (raw[3] >> 8) | (raw[4] << 24);
    esimd::simd<float, 16> acc =
        mxfp4_gguf_blk_dot_w(static_cast<uint8_t>(raw[0]), w, xh.select<16, 1>(0), xh.select<16, 1>(16));

    // Block 1 (bytes 17..33)
    w[0] = (raw[4] >> 16) | (raw[5] << 16);
    w[1] = (raw[5] >> 16) | (raw[6] << 16);
    w[2] = (raw[6] >> 16) | (raw[7] << 16);
    w[3] = (raw[7] >> 16) | (raw[8] << 16);
    acc += mxfp4_gguf_blk_dot_w(static_cast<uint8_t>(raw[4] >> 8), w, xh.select<16, 1>(32), xh.select<16, 1>(48));

    // Block 2 (bytes 34..50)
    w[0] = (raw[8] >> 24) | (raw[9] << 8);
    w[1] = (raw[9] >> 24) | (raw[10] << 8);
    w[2] = (raw[10] >> 24) | (raw[11] << 8);
    w[3] = (raw[11] >> 24) | (raw[12] << 8);
    acc += mxfp4_gguf_blk_dot_w(static_cast<uint8_t>(raw[8] >> 16), w, xh.select<16, 1>(64), xh.select<16, 1>(80));

    // Block 3 (bytes 51..67)
    w[0] = raw[13];
    w[1] = raw[14];
    w[2] = raw[15];
    w[3] = tail;
    acc += mxfp4_gguf_blk_dot_w(static_cast<uint8_t>(raw[12] >> 24), w, xh.select<16, 1>(96), xh.select<16, 1>(112));

    return acc;
}

ESIMD_INLINE float clamped_relu2(float v, float limit) {
    if (v <= 0.0f) return 0.0f;
    float s = v;
    if (limit > 0.0f) {
        const float a = v / limit;
        const float e = esimd::exp(esimd::simd<float, 1>(2.0f * a))[0];
        s = limit * (1.0f - 2.0f / (e + 1.0f));
    }
    return s > 0.0f ? s * s : 0.0f;
}

}  // namespace

int rsycl_mxfp4_experts_esimd(rsycl_ctx* c, const void* up_v, const void* down_v, int latent, int hidden,
                              const uint32_t* pairs, int n, const float* x, float* out, void* scratch, float limit) {
    if (n < 1 || latent != kLatent || hidden != kHidden) return 2;
    const uint8_t* up = static_cast<const uint8_t*>(up_v);
    const uint8_t* down = static_cast<const uint8_t*>(down_v);
    sycl::half* h_fp16 = static_cast<sycl::half*>(scratch);
    try {
        // Stage 1: up [n, 4096] = clamped_relu2(W_up[e] * x), 4 rows per ESIMD work-item.
        constexpr int kUpRows = 4;
        constexpr int kWg = 16;
        const size_t up_groups = (size_t)n * (kHidden / kUpRows);  // n * 1024
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>(up_groups, kWg),
                                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int p = (int)(gid / (kHidden / kUpRows));
            const int r0 = (int)(gid % (kHidden / kUpRows)) * kUpRows;
            const uint32_t exp_id = pairs[2 * p];
            const size_t exp_off = (size_t)exp_id * kHidden * kUpRowBytes;

            // Load x (768 FP32 -> 768 FP16) once into registers.
            esimd::simd<sycl::half, kLatent> xh;
#pragma unroll
            for (int b = 0; b < kBl; b++) {
                esimd::simd<float, kBlock> xf = esimd::block_load<float, kBlock>(x + b * kBlock);
                xh.select<kBlock, 1>(b * kBlock) = xf;
            }

            esimd::simd<sycl::half, kUpRows> h_out;
#pragma unroll
            for (int rr = 0; rr < kUpRows; rr++) {
                const uint32_t* row_u32 =
                    reinterpret_cast<const uint32_t*>(up + exp_off + (size_t)(r0 + rr) * kUpRowBytes);
                esimd::simd<float, 16> acc = 0.0f;
#pragma unroll
                for (int grp = 0; grp < kBl / 4; grp++) {
                    acc += mxfp4_gguf_4blk_dot(row_u32 + grp * 17, xh.select<128, 1>(grp * 128));
                }
                const float v = esimd::reduce<float>(acc, std::plus<>());
                h_out[rr] = sycl::half(clamped_relu2(v, limit));
            }
            esimd::block_store<sycl::half, kUpRows>(h_fp16 + (size_t)p * kHidden + r0, h_out, esimd::element_aligned);
        }));

        // Stage 2: down [n, 768] = W_down[e] * h_fp16[p], 2 rows per ESIMD work-item, with zero-block skip.
        constexpr int kDnRows = 2;
        const size_t dn_groups = (size_t)n * (kLatent / kDnRows);  // n * 384
        rsycl_rec(c, c->q.parallel_for(sycl::nd_range<1>(dn_groups, kWg),
                                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t gid = it.get_global_id(0);
            const int p = (int)(gid / (kLatent / kDnRows));
            const int r0 = (int)(gid % (kLatent / kDnRows)) * kDnRows;
            const uint32_t exp_id = pairs[2 * p];
            const size_t exp_off = (size_t)exp_id * kLatent * kDownRowBytes;
            const uint8_t* row0 = down + exp_off + (size_t)r0 * kDownRowBytes;
            const uint8_t* row1 = row0 + kDownRowBytes;
            const sycl::half* hp = h_fp16 + (size_t)p * kHidden;

            esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
            for (int b = 0; b < kBh; b++) {
                esimd::simd<sycl::half, kBlock> hb = esimd::block_load<sycl::half, kBlock>(hp + b * kBlock);
                // ReLU^2 sparsity: skip MXFP4 weight loads when all 32 activations in the block are zero.
                esimd::simd<uint16_t, kBlock> bits = hb.template bit_cast_view<uint16_t>().read();
                if (esimd::reduce<uint32_t>(esimd::simd<uint32_t, kBlock>(bits), std::plus<>()) == 0u) continue;
                const auto hlo = hb.select<16, 1>(0);
                const auto hhi = hb.select<16, 1>(16);
                acc0 += mxfp4_gguf_blk_dot(row0 + b * kBlkBytes, hlo, hhi);
                acc1 += mxfp4_gguf_blk_dot(row1 + b * kBlkBytes, hlo, hhi);
            }
            esimd::simd<float, kDnRows> yv;
            yv[0] = esimd::reduce<float>(acc0, std::plus<>());
            yv[1] = esimd::reduce<float>(acc1, std::plus<>());
            esimd::block_store<float, kDnRows>(out + (size_t)p * kLatent + r0, yv, esimd::element_aligned);
        }));
    } catch (...) {
        return 1;
    }
    return 0;
}
#endif

// SYCL implementation (RSYCL_STUB undefined, built with `icpx -fsycl`) and host stub.
#include "rsycl.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef RSYCL_STUB
#include <sycl/sycl.hpp>

struct rsycl_ctx {
    sycl::queue q;
};

static std::vector<sycl::device> gpus() {
    std::vector<sycl::device> v;
    for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) v.push_back(d);
    return v;
}

int rsycl_is_stub(void) { return 0; }
int rsycl_device_count(void) { return (int)gpus().size(); }
const char* rsycl_device_name(int i) {
    static std::vector<std::string> names;
    if (names.empty())
        for (auto& d : gpus()) names.push_back(d.get_info<sycl::info::device::name>());
    return i >= 0 && i < (int)names.size() ? names[i].c_str() : nullptr;
}
rsycl_ctx* rsycl_ctx_new(int device) {
    auto g = gpus();
    if (device < 0 || device >= (int)g.size()) return nullptr;
    try {
        return new rsycl_ctx{sycl::queue(g[device], sycl::property::queue::in_order())};
    } catch (...) {
        return nullptr;
    }
}
void rsycl_ctx_free(rsycl_ctx* c) { delete c; }
void* rsycl_alloc(rsycl_ctx* c, size_t n) {
    try {
        return sycl::malloc_device(n ? n : 1, c->q);
    } catch (...) {
        return nullptr;
    }
}
void rsycl_free(rsycl_ctx* c, void* p) { sycl::free(p, c->q); }
int rsycl_upload(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    try {
        c->q.memcpy(dst, src, n).wait();
        return 0;
    } catch (...) {
        return 1;
    }
}
int rsycl_download(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    return rsycl_upload(c, dst, src, n);
}
int rsycl_wait(rsycl_ctx* c) {
    try {
        c->q.wait_and_throw();
        return 0;
    } catch (...) {
        return 1;
    }
}

// One work-group of one sub-group (32 lanes) per (row, token); lane l takes blocks l, l+32, ...
// and the sub-group reduces the partial sums (the same shape as the Vulkan matvec).
int rsycl_matvec_q8_0(rsycl_ctx* c, const void* w, const float* x, float* y, int rows, int cols,
                      int tokens) {
    if (cols % 32 != 0) return 2;
    const int nb = cols / 32;
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    try {
        c->q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t)tokens, (size_t)rows * 32),
                                  sycl::range<2>(1, 32)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t t = it.get_group(0), r = it.get_group(1);
                    const int lane = (int)it.get_local_id(1);
                    const uint8_t* row = wb + r * (size_t)nb * 34;
                    const float* xt = x + t * (size_t)cols;
                    float acc = 0.f;
                    for (int b = lane; b < nb; b += 32) {
                        const uint8_t* blk = row + (size_t)b * 34;
                        const uint16_t hb = (uint16_t)(blk[0] | (blk[1] << 8));
                        const float d = (float)sycl::bit_cast<sycl::half>(hb);
                        float s = 0.f;
                        for (int k = 0; k < 32; k++)
                            s += (float)(int8_t)blk[2 + k] * xt[b * 32 + k];
                        acc += d * s;
                    }
                    acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                    if (lane == 0) y[t * (size_t)rows + r] = acc;
                });
        });
        return 0;
    } catch (...) {
        return 1;
    }
}

#else  // ---- host stub: same interface, plain C++ ----------------------------------------------

struct rsycl_ctx {};

static float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = (float)m * 5.9604645e-8f;  // subnormal: m * 2^-24
    else if (e == 31) v = m ? __builtin_nanf("") : __builtin_inff();
    else v = (1.f + (float)m / 1024.f) * (float)(1 << e) / 32768.f;  // 2^(e-15)
    return s ? -v : v;
}

int rsycl_is_stub(void) { return 1; }
int rsycl_device_count(void) { return 0; }
const char* rsycl_device_name(int i) { return i == 0 ? "host stub (no oneAPI)" : nullptr; }
rsycl_ctx* rsycl_ctx_new(int device) { return device == 0 ? new rsycl_ctx{} : nullptr; }
void rsycl_ctx_free(rsycl_ctx* c) { delete c; }
void* rsycl_alloc(rsycl_ctx*, size_t n) { return std::malloc(n ? n : 1); }
void rsycl_free(rsycl_ctx*, void* p) { std::free(p); }
int rsycl_upload(rsycl_ctx*, void* dst, const void* src, size_t n) {
    std::memcpy(dst, src, n);
    return 0;
}
int rsycl_download(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    return rsycl_upload(c, dst, src, n);
}
int rsycl_wait(rsycl_ctx*) { return 0; }
int rsycl_matvec_q8_0(rsycl_ctx*, const void* w, const float* x, float* y, int rows, int cols,
                      int tokens) {
    if (cols % 32 != 0) return 2;
    const int nb = cols / 32;
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    for (int t = 0; t < tokens; t++)
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = wb + ((size_t)r * nb + b) * 34;
                const float d = half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
                float s = 0.f;
                for (int k = 0; k < 32; k++) s += (float)(int8_t)blk[2 + k] * x[(size_t)t * cols + b * 32 + k];
                acc += d * s;
            }
            y[(size_t)t * rows + r] = (float)acc;
        }
    return 0;
}
#endif

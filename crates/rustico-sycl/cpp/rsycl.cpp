// SYCL implementation (RSYCL_STUB undefined, built with `icpx -fsycl`) and host stub.
#include "dequant.h"
#include "rsycl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef RSYCL_STUB
#include "ctx.h"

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
rsycl_ctx* rsycl_ctx_new(int device, int flags) {
    auto g = gpus();
    if (device < 0 || device >= (int)g.size()) return nullptr;
    try {
        const bool prof = flags & RSYCL_PROFILE;
        sycl::property_list props = prof ? sycl::property_list{sycl::property::queue::in_order(),
                                                               sycl::property::queue::enable_profiling()}
                                         : sycl::property_list{sycl::property::queue::in_order()};
        auto* c = new rsycl_ctx{sycl::queue(g[device], props)};
        c->prof = prof;
        return c;
    } catch (...) {
        return nullptr;
    }
}
void rsycl_ctx_free(rsycl_ctx* c) {
    if (!c) return;
    try {
        c->q.wait();
        if (c->stage) sycl::free(c->stage, c->q);
    } catch (...) {
    }
    delete c;
}
void* rsycl_alloc(rsycl_ctx* c, size_t n) {
    try {
        return sycl::malloc_device(n ? n : 1, c->q);
    } catch (...) {
        return nullptr;
    }
}
void rsycl_free(rsycl_ctx* c, void* p) {
    // queued kernels may still read the block: wait before releasing it
    try {
        c->q.wait();
    } catch (...) {
    }
    sycl::free(p, c->q);
}
int rsycl_upload(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    try {
        auto e = c->q.memcpy(dst, src, n);
        rsycl_rec(c, e);
        e.wait();
        return 0;
    } catch (...) {
        return 1;
    }
}
int rsycl_download(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    return rsycl_upload(c, dst, src, n);
}
int rsycl_upload_async(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    if (n == 0) return 0;
    try {
        if (!c->stage) {
            c->stage_len = RSYCL_STAGE_BYTES;
            c->stage = static_cast<uint8_t*>(sycl::malloc_host(c->stage_len, c->q));
            if (!c->stage) return 1;
        }
        // too large for the ring: a plain (blocking) copy
        if (n > c->stage_len / 4) return rsycl_upload(c, dst, src, n);
        const size_t at = (c->stage_head + 63) & ~(size_t)63;
        if (at + n > c->stage_len) {
            // every queued copy out of the ring must be done before its bytes are overwritten
            c->q.wait();
            c->stage_head = 0;
            c->stage_wraps++;
            return rsycl_upload_async(c, dst, src, n);
        }
        std::memcpy(c->stage + at, src, n);
        c->stage_head = at + n;
        rsycl_rec(c, c->q.memcpy(dst, c->stage + at, n));
        return 0;
    } catch (...) {
        return 1;
    }
}
uint64_t rsycl_stage_wraps(rsycl_ctx* c) { return c->stage_wraps; }

// ---- device-timestamp profile -------------------------------------------------------------------
size_t rsycl_prof_tag(rsycl_ctx* c, int32_t tag) {
    if (!c->prof) return 0;
    for (size_t i = c->tag.size(); i > 0 && c->tag[i - 1] < 0; i--) c->tag[i - 1] = tag;
    return c->ev.size();
}
size_t rsycl_prof_collect(rsycl_ctx* c, uint64_t* out, size_t max) {
    if (!c->prof) return 0;
    try {
        c->q.wait();
        const size_t n = std::min(max, c->ev.size());
        namespace event_profiling = sycl::info::event_profiling;
        for (size_t i = 0; i < n; i++) {
            auto& e = c->ev[i];
            out[4 * i] = (uint64_t)(int64_t)c->tag[i];
            out[4 * i + 1] = e.get_profiling_info<event_profiling::command_submit>();
            out[4 * i + 2] = e.get_profiling_info<event_profiling::command_start>();
            out[4 * i + 3] = e.get_profiling_info<event_profiling::command_end>();
        }
        c->ev.erase(c->ev.begin(), c->ev.begin() + n);
        c->tag.erase(c->tag.begin(), c->tag.begin() + n);
        return n;
    } catch (...) {
        return 0;
    }
}
int rsycl_wait(rsycl_ctx* c) {
    try {
        c->q.wait_and_throw();
        return 0;
    } catch (...) {
        return 1;
    }
}

// One work-group of one sub-group (32 lanes) per (token, row); lane l takes blocks l, l+32, ...
// and the sub-group reduces the partial sums (the same shape as the Vulkan matvec). The decoding
// is rd::lane_sum_t, shared with the host stub.
int rsycl_matvec(rsycl_ctx* c, int type, const void* w, const float* x, float* y, int rows, int cols,
                 int tokens, const uint32_t* tables) {
    if (type < 0 || type >= rd::N_TYPES || cols % rd::block_vals(type) != 0) return 2;
    const int nb = cols / rd::block_vals(type);
    const size_t row_bytes = (size_t)nb * rd::block_bytes(type);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    try {
        if (tokens > 1) {
            // Several tokens per sub-group: every weight is read and decoded once for up to 4 (or 8)
            // tokens (the verification pass of speculative decoding and small prefill chunks).
            const bool wide = tokens > 4;
            const int nt = wide ? 8 : 4;
            const size_t groups = ((size_t)tokens + nt - 1) / nt;
            rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(groups, (size_t)rows * 32), sycl::range<2>(1, 32)),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                        const size_t g = it.get_group(0), r = it.get_group(1);
                        const int lane = (int)it.get_local_id(1);
                        const int t0 = (int)g * nt, tn = sycl::min(nt, tokens - t0);
                        float acc[8];
                        if (wide)
                            rd::lane_sum_nt<8>(type, wb + r * row_bytes, tables, x + (size_t)t0 * cols, (size_t)cols, tn, nb, lane, 32, acc);
                        else
                            rd::lane_sum_nt<4>(type, wb + r * row_bytes, tables, x + (size_t)t0 * cols, (size_t)cols, tn, nb, lane, 32, acc);
                        for (int t = 0; t < tn; t++) {
                            const float v = sycl::reduce_over_group(it.get_sub_group(), acc[t], sycl::plus<float>());
                            if (lane == 0) y[(size_t)(t0 + t) * rows + r] = v;
                        }
                    });
            }));
            return 0;
        }
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t)tokens, (size_t)rows * 32),
                                  sycl::range<2>(1, 32)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t t = it.get_group(0), r = it.get_group(1);
                    const int lane = (int)it.get_local_id(1);
                    float acc = rd::lane_sum_t(type, wb + r * row_bytes, tables, x + t * (size_t)cols, nb, lane, 32);
                    acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                    if (lane == 0) y[t * (size_t)rows + r] = acc;
                });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

#else  // ---- host stub: same interface, plain C++ ----------------------------------------------

struct rsycl_ctx {};

int rsycl_is_stub(void) { return 1; }
int rsycl_device_count(void) { return 0; }
const char* rsycl_device_name(int i) { return i == 0 ? "host stub (no oneAPI)" : nullptr; }
rsycl_ctx* rsycl_ctx_new(int device, int) { return device == 0 ? new rsycl_ctx{} : nullptr; }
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
int rsycl_upload_async(rsycl_ctx* c, void* dst, const void* src, size_t n) {
    return rsycl_upload(c, dst, src, n);
}
uint64_t rsycl_stage_wraps(rsycl_ctx*) { return 0; }
size_t rsycl_prof_tag(rsycl_ctx*, int32_t) { return 0; }
size_t rsycl_prof_collect(rsycl_ctx*, uint64_t*, size_t) { return 0; }
int rsycl_wait(rsycl_ctx*) { return 0; }
int rsycl_matvec(rsycl_ctx*, int type, const void* w, const float* x, float* y, int rows, int cols,
                 int tokens, const uint32_t* tables) {
    if (type < 0 || type >= rd::N_TYPES || cols % rd::block_vals(type) != 0) return 2;
    const int nb = cols / rd::block_vals(type);
    const size_t row_bytes = (size_t)nb * rd::block_bytes(type);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    for (int t = 0; t < tokens; t++)
        for (int r = 0; r < rows; r++) {
            // the same lane split and summation order as the SYCL kernel (32 lanes, then a sum)
            float acc = 0.f;
            for (int lane = 0; lane < 32; lane++)
                acc += rd::lane_sum_t(type, wb + (size_t)r * row_bytes, tables, x + (size_t)t * cols, nb, lane, 32);
            y[(size_t)t * rows + r] = acc;
        }
    return 0;
}
#endif

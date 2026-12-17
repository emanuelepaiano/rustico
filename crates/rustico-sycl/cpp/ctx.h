// The SYCL context (one in-order queue), shared by rsycl.cpp, blocks.cpp and gemm.cpp. SYCL builds only.
#pragma once
#ifndef RSYCL_STUB
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

struct rsycl_ctx {
    sycl::queue q;
    // Device-timestamp profile (`RUSTICO_SYCL_PROFILE=1`): the queue has `enable_profiling` and every
    // command's event is kept with the tag of the Rust call that enqueued it (rsycl_prof_tag), so the
    // timings come from the device and the queue is never drained for them.
    bool prof = false;
    std::vector<sycl::event> ev;
    std::vector<int32_t> tag;  // -1 until the call that enqueued the command tags it
    // Pinned staging ring for rsycl_upload_async: the bytes are copied here at once (the caller's
    // memory may go away) and the device copy runs in queue order. When the ring wraps, the queue is
    // drained first so that no queued copy still reads the region being overwritten.
    uint8_t* stage = nullptr;
    size_t stage_len = 0, stage_head = 0;
    uint64_t stage_wraps = 0;
};

// Keeps the event of a command just enqueued on `c->q` (profile only).
inline void rsycl_rec(rsycl_ctx* c, const sycl::event& e) {
    if (c->prof) {
        c->ev.push_back(e);
        c->tag.push_back(-1);
    }
}
#endif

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
    // q8_1 copy of the activations for the integer-dot matvec (rsycl.cpp, mmvq): grown on demand,
    // never shrunk (a free drains the queue).
    uint8_t* q8 = nullptr;
    size_t q8_cap = 0;
    // The kept input of rsycl_q8_keep: its q8_1 copy (q8k) is made by the first matvec that reads it
    // and reused by the next ones, until rsycl_q8_release.
    const float* keep_x = nullptr;
    int keep_rows = 0, keep_cols = 0;
    bool keep_ready = false;
    uint8_t* q8k = nullptr;
    size_t q8k_cap = 0;
    uint64_t q8_quantized = 0, q8_reused = 0;
    // Scratch bf16 activations buffer for S3.1 high-M XMX prefill (grown on demand, freed on ctx free).
    uint16_t* x_bf16 = nullptr;
    size_t x_bf16_cap = 0;
    // Scratch buffer for DeltaNet Chunked WY XMX prefill (grown on demand, freed on ctx free).
    uint8_t* dn_pf = nullptr;
    size_t dn_pf_cap = 0;
    // Integer-dot matvec for the types that have one (MMVQ_TYPES in rsycl.cpp: every quantized type but IQ1_S); off: the float decode of rd::lane_sum.
    // Default on, off with RUSTICO_SYCL_NO_MMVQ; rsycl_set_mmvq changes it.
    bool mmvq = true;
    // Graph probe (rsycl_graph_*, tests/graph_probe.rs): while recording, commands go into a SYCL
    // graph instead of running and the waits are skipped; after `rec_limit` commands (0: no limit)
    // the recording stops and the rest runs eagerly. Level Zero only.
    bool recording = false;
    void* graph = nullptr;  // command_graph<modifiable>*
    void* exec = nullptr;   // command_graph<executable>*
    int rec_cmds = 0, rec_limit = 0; bool rec_cut = false;
    int rec_allocs = 0, rec_frees = 0, rec_waits = 0, rec_wraps = 0;
};

// Integer-dot matvec_ids (rsycl.cpp); -1 when the type has none.
int rsycl_mmvq_ids(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* ids, int rows,
                   int cols, int slots, int xdiv, const uint32_t* tables);

// Keeps the event of a command just enqueued on `c->q` (profile only).
void rsycl_graph_cut(rsycl_ctx* c);
inline void rsycl_rec(rsycl_ctx* c, const sycl::event& e) {
    if (c->recording) rsycl_graph_cut(c);
    if (c->prof) {
        c->ev.push_back(e);
        c->tag.push_back(-1);
    }
}
#endif

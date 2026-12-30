// SYCL implementation (RSYCL_STUB undefined, built with `icpx -fsycl`) and host stub.
#include "dequant.h"
#include "rsycl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef RSYCL_STUB
#include "ctx.h"


// Enable Level Zero immediate command lists by default (before UR initializes) so mixing ESIMD
// and regular SYCL kernels never stalls on command-list close/submit boundaries (~13 ms saved on
// k=8 verify). Respects an explicit user override (overwrite = 0).
__attribute__((constructor)) static void rsycl_init_env() {
    setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1", 0);
}

// Enumerated once: concurrent `sycl::device::get_devices` calls can corrupt the heap inside libsycl
// (oneAPI 2026.3, in `detail::parseAllowList`). The function-local static is initialized by one
// thread; it is never destroyed, so no SYCL object outlives the runtime at exit.
static const std::vector<sycl::device>& gpus() {
    static const auto* v = new std::vector<sycl::device>(
        sycl::device::get_devices(sycl::info::device_type::gpu));
    return *v;
}

int rsycl_is_stub(void) { return 0; }
int rsycl_device_count(void) { return (int)gpus().size(); }
const char* rsycl_device_name(int i) {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> n;
        for (auto& d : gpus()) n.push_back(d.get_info<sycl::info::device::name>());
        return n;
    }();
    return i >= 0 && i < (int)names.size() ? names[i].c_str() : nullptr;
}
const char* rsycl_device_backend(int i) {
    const auto& g = gpus();
    if (i < 0 || i >= (int)g.size()) return nullptr;
    switch (g[i].get_backend()) {
        case sycl::backend::opencl: return "OpenCL";
        case sycl::backend::ext_oneapi_level_zero: return "Level Zero";
        default: return "other";
    }
}
int rsycl_device_mem(int i, unsigned long long* total, unsigned long long* free) {
    const auto& g = gpus();
    if (i < 0 || i >= (int)g.size()) return 1;
    try {
        *total = g[i].get_info<sycl::info::device::global_mem_size>();
        *free = 0;
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 5
        if (g[i].has(sycl::aspect::ext_intel_free_memory))
            *free = g[i].get_info<sycl::ext::intel::info::device::free_memory>();
#endif
        return 0;
    } catch (...) {
        return 1;
    }
}
rsycl_ctx* rsycl_ctx_new(int device, int flags) {
    const auto& g = gpus();
    if (device < 0 || device >= (int)g.size()) return nullptr;
    try {
        const bool prof = flags & RSYCL_PROFILE;
        sycl::property_list props = prof ? sycl::property_list{sycl::property::queue::in_order(),
                                                               sycl::property::queue::enable_profiling()}
                                         : sycl::property_list{sycl::property::queue::in_order()};
        auto* c = new rsycl_ctx{sycl::queue(g[device], props)};
        c->prof = prof;
        c->mmvq = std::getenv("RUSTICO_SYCL_NO_MMVQ") == nullptr;
        return c;
    } catch (...) {
        return nullptr;
    }
}
void rsycl_set_mmvq(rsycl_ctx* c, int on) { c->mmvq = on != 0; }
void rsycl_ctx_free(rsycl_ctx* c) {
    if (!c) return;
    try {
        c->q.wait();
        if (c->stage) sycl::free(c->stage, c->q);
        if (c->q8) sycl::free(c->q8, c->q);
        if (c->q8k) sycl::free(c->q8k, c->q);
        if (c->x_bf16) sycl::free(c->x_bf16, c->q);
        if (c->dn_pf) sycl::free(c->dn_pf, c->q);
    } catch (...) {
    }
    delete c;
}
void* rsycl_alloc(rsycl_ctx* c, size_t n) {
    try {
        if (c->recording) c->rec_allocs++;
        // 4 KiB alignment guarantees aligned 256B/512B ESIMD block_load / prefetch with cache hints.
        return sycl::aligned_alloc_device(4096, n ? n : 1, c->q);
    } catch (...) {
        return nullptr;
    }
}
void rsycl_free(rsycl_ctx* c, void* p) {
    // queued kernels may still read the block: wait before releasing it
    if (c->recording) c->rec_frees++;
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
        if (!c->recording) e.wait();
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
            if (c->recording) c->rec_wraps++;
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
// ---- graph probe ---------------------------------------------------------------------------------
namespace sexp = sycl::ext::oneapi::experimental;
using mgraph = sexp::command_graph<sexp::graph_state::modifiable>;
using xgraph = sexp::command_graph<sexp::graph_state::executable>;
void rsycl_graph_cut(rsycl_ctx* c) {
    if (++c->rec_cmds == c->rec_limit) {
        static_cast<mgraph*>(c->graph)->end_recording(c->q);
        c->recording = false;
        c->rec_cut = true;
    }
}
int rsycl_graph_begin(rsycl_ctx* c, int limit) {
    try {
        c->rec_limit = limit;
        c->rec_cmds = 0;
        c->rec_cut = false;
        c->q.wait();
        delete static_cast<mgraph*>(c->graph);
        c->graph = new mgraph(c->q.get_context(), c->q.get_device());
        static_cast<mgraph*>(c->graph)->begin_recording(c->q);
        c->recording = true;
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "rsycl_graph_begin: %s\n", e.what());
        return 1;
    }
}
int rsycl_graph_end(rsycl_ctx* c) {
    try {
        auto* g = static_cast<mgraph*>(c->graph);
        if (!c->rec_cut) g->end_recording(c->q);
        c->recording = false;
        c->q.wait();  // the commands after the cut ran eagerly
        if (c->rec_allocs || c->rec_frees || c->rec_waits || c->rec_wraps)
            fprintf(stderr, "graph probe: %d allocs, %d frees, %d waits, %d ring wraps while recording\n",
                    c->rec_allocs, c->rec_frees, c->rec_waits, c->rec_wraps);
        delete static_cast<xgraph*>(c->exec);
        c->exec = new xgraph(g->finalize());
        return (int)g->get_nodes().size();
    } catch (const std::exception& e) {
        c->recording = false;
        fprintf(stderr, "rsycl_graph_end: %s\n", e.what());
        return -1;
    }
}
int rsycl_graph_replay(rsycl_ctx* c, int n, int wait_each) {
    try {
        auto* x = static_cast<xgraph*>(c->exec);
        for (int i = 0; i < n; i++) {
            c->q.ext_oneapi_graph(*x);
            if (wait_each) c->q.wait();
        }
        c->q.wait_and_throw();
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "rsycl_graph_replay: %s\n", e.what());
        return 1;
    }
}
int rsycl_wait(rsycl_ctx* c) {
    if (c->recording) {
        c->rec_waits++;
        return 0;
    }
    try {
        c->q.wait_and_throw();
        return 0;
    } catch (...) {
        return 1;
    }
}

// Sub-groups per row of the one-token matvec. One sub-group per row leaves most of the device idle
// on matrices with few rows (260 x 8192, 512 x 2048, 1 x 2048): give each row enough sub-groups to
// reach about RSYCL_SPLITK_TARGET in all (`RUSTICO_SYCL_SPLITK=<n>` overrides it, 0 turns split-K
// off), a power of two up to 16, with at least 4 blocks per sub-group.
static int splitk_ways(int rows, int nb) {
    static const long target = [] {
        const char* e = std::getenv("RUSTICO_SYCL_SPLITK");
        return e ? std::atol(e) : (long)RSYCL_SPLITK_TARGET;
    }();
    if (target <= 0 || rows <= 0) return 1;
    int s = 1;
    while (s < 16 && (long)rows * s < target && nb / (2 * s) >= 4) s *= 2;
    return s;
}

// ---- integer-dot matvec (mmvq) -----------------------------------------------------------------
//
// Ported from crates/rustico-cuda/kernels/mmvq.cu, itself ported from llama.cpp (MIT, commit
// 5c28615b8): `ggml/src/ggml-cuda/vecdotq.cuh` (`vec_dot_q6_K_q8_1`), `mmvq.cu` (`mul_mat_vec_q`)
// and `quantize.cu` (`quantize_q8_1`). The activations are quantized to q8_1 (blocks of 32 int8,
// f16 scale and f16 scaled sum), the weights stay in their GGUF blocks, and a lane multiplies two
// 32-bit words of quants of one block with `dot_acc` (dp4a). Same numerics as the CUDA backend.

constexpr int Q8_1_BYTES = 36;

namespace mv {

inline float h2f(const uint8_t* p) {
    return (float)sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t*>(p));
}
// 32-bit word i of x, 2-byte aligned.
inline int int_b2(const uint8_t* x, int i) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int)((uint32_t)x16[2 * i] | ((uint32_t)x16[2 * i + 1] << 16));
}
// Signed 4 × int8 dot product plus c: the IGC builtin is the dp4a instruction of Xe (a portable
// dot_acc is not turned into it).
#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int c, int a, int b, bool sat) __attribute__((const));
inline int dp4a(int a, int b, int c) { return __builtin_IB_dp4a_ss(c, a, b, false); }
#else
inline int dp4a(int a, int b, int c) {
    for (int k = 0; k < 4; k++) c += (int)(int8_t)(a >> (8 * k)) * (int)(int8_t)(b >> (8 * k));
    return c;
}
#endif

// Part iqs (0, 2, …, 30) of Q6_K block b against the q8_1 blocks q that cover it.
// Q6_K and Q8_0 parts decoded once (`*_pre`), then multiplied by each token's q8_1 (`*_dotp`) with
// vec_dot_q6_K_q8_1 / vec_dot_q8_0_q8_1's arithmetic in its order.
struct Q6Part {
    int v[2][2];  // [sub-block i][word j]: the 6-bit codes as bytes
    int sc[2];
    int bq8, uo;  // first q8_1 block, word offset in it
    float d;
};

inline Q6Part q6_k_pre(const uint8_t* b, int iqs) {
    Q6Part k;
    k.bq8 = 4 * (iqs / 16) + (iqs % 16) / 8;
    k.uo = iqs % 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    int vl[2], vh[2];
    for (int j = 0; j < 2; ++j) {
        vl[j] = int_b2(b, iqs + j);
        vh[j] = int_b2(b + 128, 8 * (iqs / 16) + iqs % 8 + j) >> vh_shift;
    }
    const int8_t* scales = reinterpret_cast<const int8_t*>(b + 192) + scale_offset;
    for (int i = 0; i < 2; ++i) {
        k.sc[i] = scales[4 * i];
        for (int j = 0; j < 2; ++j)
            k.v[i][j] = ((vl[j] >> (4 * i)) & 0x0F0F0F0F) | (((vh[j] >> (4 * i)) << 4) & 0x30303030);
    }
    k.d = h2f(b + 208);
    return k;
}

inline float q6_k_dotp(const Q6Part& k, const uint8_t* q) {
    float sumf = 0.f;
    for (int i = 0; i < 2; ++i) {
        const uint8_t* qb = q + (k.bq8 + 2 * i) * Q8_1_BYTES;
        const int* q8 = reinterpret_cast<const int*>(qb + 4);
        int sumi = 0;
        for (int j = 0; j < 2; ++j) {
            const int u = q8[k.uo + j];
            sumi = dp4a(k.v[i][j], u, sumi);
            sumi = dp4a((int)0xE0E0E0E0, u, sumi);  // - 32 per value
        }
        sumf += h2f(qb) * (float)(sumi * k.sc[i]);
    }
    return k.d * sumf;
}

inline float vec_dot_q6_k(const uint8_t* b, const uint8_t* q, int iqs) { return q6_k_dotp(q6_k_pre(b, iqs), q); }

// Part iqs (0, 2, 4, 6) of a Q8_0 block.
struct Q8Part {
    int w[2];
    int iqs;
    float d;
};

inline Q8Part q8_0_pre(const uint8_t* b, int iqs) {
    Q8Part k;
    for (int i = 0; i < 2; ++i) k.w[i] = int_b2(b + 2, iqs + i);
    k.iqs = iqs;
    k.d = h2f(b);
    return k;
}

inline float q8_0_dotp(const Q8Part& k, const uint8_t* q) {
    const int* q8 = reinterpret_cast<const int*>(q + 4);
    int sumi = 0;
    for (int i = 0; i < 2; ++i) sumi = dp4a(k.w[i], q8[k.iqs + i], sumi);
    return k.d * h2f(q) * (float)sumi;
}

// Part iqs (0, 2) of a Q4_0 block (vec_dot_q4_0_q8_1: two words of nibbles; the low nibbles meet the
// first q8_1 words, the high ones the words 4 further; the -8 offset is folded in with the q8_1 sum).
struct Q40Part {
    int v[2];
    int iqs;
    float d;
};

inline Q40Part q4_0_pre(const uint8_t* b, int iqs) {
    Q40Part k;
    for (int i = 0; i < 2; ++i) k.v[i] = int_b2(b + 2, iqs + i);
    k.iqs = iqs;
    k.d = h2f(b);
    return k;
}

inline float q4_0_dotp(const Q40Part& k, const uint8_t* q) {
    const int* q8 = reinterpret_cast<const int*>(q + 4);
    int sumi = 0, sumq = 0;
    for (int i = 0; i < 2; ++i) {
        const int u0 = q8[k.iqs + i], u1 = q8[k.iqs + i + 4];
        sumi = dp4a(k.v[i] & 0x0F0F0F0F, u0, sumi);
        sumi = dp4a((k.v[i] >> 4) & 0x0F0F0F0F, u1, sumi);
        sumq = dp4a(0x01010101, u0, sumq);  // the -8 offset of the 16 values of this part,
        sumq = dp4a(0x01010101, u1, sumq);  // with the exact sum (not ggml's f16 d8 · sum)
    }
    return k.d * h2f(q) * (float)(sumi - 8 * sumq);
}

// Part iqs (0, 2, 4, 6) of Q8_0 block b against its q8_1 block q.
inline float vec_dot_q8_0(const uint8_t* b, const uint8_t* q, int iqs) { return q8_0_dotp(q8_0_pre(b, iqs), q); }

// ---- IQ types (vec_dot_iq*_q8_1 of ggml-cuda through crates/rustico-cuda/kernels/mmvq.cu). The grids
// come from the table buffer (rustico_quant::iq_buffer, word offsets rd::T_*): a 64-bit grid entry
// is two words, low first. The CUDA byte-SIMD intrinsics are written out in 32-bit arithmetic.

// __vcmpne4(x, 0): 0xFF in each byte of x that is not zero.
inline uint32_t bytes_ne0(uint32_t x) {
    const uint32_t t = (((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x) & 0x80808080u;
    return (t >> 7) * 0xFFu;
}
// __vsub4(a, b): byte-wise a - b, without borrows between bytes.
inline uint32_t sub4(uint32_t a, uint32_t b) {
    return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
}
// ±grid bytes: the bytes whose sign bit is set in `sel` (one bit per byte) negated.
inline int signed_grid(uint32_t g, uint32_t sel) {
    const uint32_t m = bytes_ne0(sel);
    return (int)sub4(g ^ m, m);
}
inline uint32_t unpack_ksigns(uint32_t v) {
    const uint32_t p = (uint32_t)sycl::popcount(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
inline uint32_t g64lo(const uint32_t* tab, uint32_t base, uint32_t i) { return tab[base + 2 * i]; }
inline uint32_t g64hi(const uint32_t* tab, uint32_t base, uint32_t i) { return tab[base + 2 * i + 1]; }
inline uint32_t byte_of(uint32_t w, int i) { return (w >> (8 * i)) & 255; }
inline const int* q8qs(const uint8_t* q, int b) { return reinterpret_cast<const int*>(q + b * Q8_1_BYTES + 4); }
inline float q8d(const uint8_t* q, int b) { return h2f(q + b * Q8_1_BYTES); }

// The grid types decoded once per part (`*_pre`: the 8 signed grid words and the scale), then
// multiplied by each token's q8_1 (`*_dotp`) with ggml's arithmetic in its order (the integer sums
// are exact; the float steps are the one-call form's), so a token gets the same bits either way.
struct GridPart {
    int g[8];
    int s0, s1;  // the type's scale(s)
    float d;
    int qb;  // the q8_1 block
};

inline GridPart iq2_xxs_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    GridPart k;
    const uint8_t* qs = b + 2;
    const uint32_t q2 = (uint32_t)int_b2(qs, iqs), aux32 = (uint32_t)int_b2(qs, iqs + 1);
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint32_t gi = byte_of(q2, k0 / 2);
        const uint32_t signs = unpack_ksigns((aux32 >> (7 * k0 / 2)) & 127);
        k.g[k0] = signed_grid(g64lo(tab, rd::T_IQ2XXS, gi), signs & 0x08040201u);
        k.g[k0 + 1] = signed_grid(g64hi(tab, rd::T_IQ2XXS, gi), signs & 0x80402010u);
    }
    k.s0 = (int)(aux32 >> 27 | 1);
    k.d = h2f(b);
    k.qb = iqs / 2;
    return k;
}
inline float iq2_xxs_dotp(const GridPart& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi = 0;
    for (int i = 0; i < 8; i++) sumi = dp4a(k.g[i], u[i], sumi);
    sumi = sumi * k.s0 / 8;
    return k.d * q8d(q, k.qb) * (float)sumi;
}

// IQ2_XS and IQ2_S: two 4-bit scales, one per half of the part
inline float iq2_two_scales_dotp(const GridPart& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi0 = 0, sumi1 = 0;
    for (int i = 0; i < 4; i++) sumi0 = dp4a(k.g[i], u[i], sumi0);
    for (int i = 4; i < 8; i++) sumi1 = dp4a(k.g[i], u[i], sumi1);
    const int sumi = (sumi0 * k.s0 + sumi1 * k.s1 + (sumi0 + sumi1) / 2) / 4;
    return k.d * q8d(q, k.qb) * (float)sumi;
}

inline GridPart iq2_xs_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    GridPart k;
    const uint8_t* qs = b + 2;
    const uint32_t w0 = (uint32_t)int_b2(qs, iqs), w1 = (uint32_t)int_b2(qs, iqs + 1);
    const uint32_t q2[4] = {w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16};
    const uint32_t scale = b[66 + iqs / 2];
    k.s0 = (int)(scale & 0x0F);
    k.s1 = (int)(scale >> 4);
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gi = q2[l0 / 2] & 0x1FF;
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        k.g[l0] = signed_grid(g64lo(tab, rd::T_IQ2XS, gi), signs & 0x08040201u);
        k.g[l0 + 1] = signed_grid(g64hi(tab, rd::T_IQ2XS, gi), signs & 0x80402010u);
    }
    k.d = h2f(b);
    k.qb = iqs / 2;
    return k;
}

inline GridPart iq2_s_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    GridPart k;
    const uint8_t* qs = b + 2;  // 32 grid bytes then 32 sign bytes
    const uint32_t qsp = (uint32_t)int_b2(qs, iqs / 2);
    const int qh = b[66 + iqs / 2];
    const uint32_t s8 = (uint32_t)int_b2(qs, 8 + iqs / 2);
    const uint32_t scale = b[74 + iqs / 2];
    k.s0 = (int)(scale & 0x0F);
    k.s1 = (int)(scale >> 4);
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gi = byte_of(qsp, l0 / 2) | (((uint32_t)qh << (8 - l0)) & 0x300);
        const uint32_t sb = byte_of(s8, l0 / 2);
        k.g[l0] = signed_grid(g64lo(tab, rd::T_IQ2S, gi), ((sb & 0x03) << 7) | ((sb & 0x0C) << 21));
        k.g[l0 + 1] = signed_grid(g64hi(tab, rd::T_IQ2S, gi), ((sb & 0x30) << 3) | ((sb & 0xC0) << 17));
    }
    k.d = h2f(b);
    k.qb = iqs / 2;
    return k;
}

inline GridPart iq3_xxs_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    GridPart k;
    const uint8_t* qs = b + 2;  // 64 grid bytes then 32 bytes of scales and signs
    const uint32_t w0 = (uint32_t)int_b2(qs, iqs), w1 = (uint32_t)int_b2(qs, iqs + 1);
    const uint32_t aux32 = (uint32_t)int_b2(qs, 16 + iqs / 2);
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t w = l0 < 4 ? w0 : w1;
        const uint32_t signs = unpack_ksigns((aux32 >> (7 * l0 / 2)) & 127);
        k.g[l0] = signed_grid(tab[rd::T_IQ3XXS + byte_of(w, l0 % 4)], signs & 0x08040201u);
        k.g[l0 + 1] = signed_grid(tab[rd::T_IQ3XXS + byte_of(w, l0 % 4 + 1)], signs & 0x80402010u);
    }
    k.s0 = (int)(aux32 >> 28);
    k.d = h2f(b);
    k.qb = iqs / 2;
    return k;
}
inline float iq3_xxs_dotp(const GridPart& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi = 0;
    for (int i = 0; i < 8; i++) sumi = dp4a(k.g[i], u[i], sumi);
    sumi = (k.s0 * sumi + sumi / 2) / 2;
    return k.d * q8d(q, k.qb) * (float)sumi;
}

inline GridPart iq3_s_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    // d @0, qs @2 (64), qh @66 (8), signs @74 (32), scales @106 (4)
    GridPart k;
    const uint8_t* qs = b + 2;
    const uint32_t w0 = (uint32_t)int_b2(qs, iqs), w1 = (uint32_t)int_b2(qs, iqs + 1);
    const int qh = b[66 + iqs / 2];
    const uint32_t s8 = (uint32_t)int_b2(b + 74, iqs / 2);
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t w = l0 < 4 ? w0 : w1;
        const uint32_t g0 = tab[rd::T_IQ3S + (byte_of(w, l0 % 4) | (((uint32_t)qh << (8 - l0)) & 0x100))];
        const uint32_t g1 = tab[rd::T_IQ3S + (byte_of(w, l0 % 4 + 1) | (((uint32_t)qh << (7 - l0)) & 0x100))];
        const uint32_t sb = byte_of(s8, l0 / 2);
        k.g[l0] = signed_grid(g0, ((sb & 0x03) << 7) | ((sb & 0x0C) << 21));
        k.g[l0 + 1] = signed_grid(g1, ((sb & 0x30) << 3) | ((sb & 0xC0) << 17));
    }
    k.s0 = 1 + 2 * ((b[106 + iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    k.d = h2f(b);
    k.qb = iqs / 2;
    return k;
}
inline float iq3_s_dotp(const GridPart& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi = 0;
    for (int i = 0; i < 8; i++) sumi = dp4a(k.g[i], u[i], sumi);
    sumi *= k.s0;
    return k.d * q8d(q, k.qb) * (float)sumi;
}

struct Iq1mPart {
    int g[8];
    float delta[4];
    int sc0, sc1;
    float dh;  // the block scale (f16 as float)
    int qb;
};

inline Iq1mPart iq1_m_pre(const uint8_t* b, int iqs, const uint32_t* tab) {
    // qs @0 (32), qh @32 (16), scales @48 (8); blocks are 56 bytes, so 4-byte aligned words
    constexpr float IQ1M_DELTA = 0.125f;
    Iq1mPart k;
    const uint32_t qsp = *reinterpret_cast<const uint32_t*>(b + 4 * iqs);
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = b[32 + 2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const uint32_t gi = byte_of(qsp, l0 / 2) | (((uint32_t)qhl & 0x07) << 8);
        k.g[l0] = (int)g64lo(tab, rd::T_IQ1S, gi);
        k.g[l0 + 1] = (int)g64hi(tab, rd::T_IQ1S, gi);
        k.delta[l0 / 2] = (qhl & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA;
    }
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(b + 48);
    const uint16_t scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    k.dh = (float)sycl::bit_cast<sycl::half>(scale);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    k.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    k.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    k.qb = iqs;
    return k;
}
inline float iq1_m_dotp(const Iq1mPart& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi[2] = {0, 0};
    float sumf[2] = {0.f, 0.f};
    for (int l0 = 0; l0 < 8; l0 += 2) {
        sumi[l0 / 4] = dp4a(k.g[l0], u[l0], sumi[l0 / 4]);
        sumi[l0 / 4] = dp4a(k.g[l0 + 1], u[l0 + 1], sumi[l0 / 4]);
        const int sumy = dp4a(u[l0 + 1], 0x01010101, dp4a(u[l0], 0x01010101, 0));
        sumf[l0 / 4] += k.delta[l0 / 2] * (float)sumy;
    }
    const float d = k.dh * q8d(q, k.qb);
    return d * (((float)sumi[0] + sumf[0]) * (float)k.sc0 + ((float)sumi[1] + sumf[1]) * (float)k.sc1);
}

inline float vec_dot_iq2_xxs(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq2_xxs_dotp(iq2_xxs_pre(b, iqs, tab), q);
}
inline float vec_dot_iq2_xs(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq2_two_scales_dotp(iq2_xs_pre(b, iqs, tab), q);
}
inline float vec_dot_iq2_s(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq2_two_scales_dotp(iq2_s_pre(b, iqs, tab), q);
}
inline float vec_dot_iq3_xxs(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq3_xxs_dotp(iq3_xxs_pre(b, iqs, tab), q);
}
inline float vec_dot_iq3_s(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq3_s_dotp(iq3_s_pre(b, iqs, tab), q);
}
inline float vec_dot_iq1_m(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t* tab) {
    return iq1_m_dotp(iq1_m_pre(b, iqs, tab), q);
}

// ---- Q4_K, Q5_K, IQ4_XS (vec_dot_q4_K_q8_1, vec_dot_q5_K_q8_1, vec_dot_iq4_xs_q8_1).

// The 6-bit scales and mins of Q4_K/Q5_K sub-blocks j, j + 1 (j = bq8_offset / 2), as in ggml.
inline void k_scales(const uint8_t* b, int bq8_offset, int* sc, int* m) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(b + 4);
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) - (int)(j >= 2);
    const uint32_t a0 = ((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi);
    const uint32_t a1 = ((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
    sc[0] = (int)(a0 & 255);
    sc[1] = (int)((a0 >> 8) & 255);
    m[0] = (int)(a1 & 255);
    m[1] = (int)((a1 >> 8) & 255);
}

// A part of a Q4_K / Q5_K block decoded once (`k_pre`), then multiplied by the q8_1 of each token
// (`k_dotp`) with vec_dot_q4_K_q8_1's arithmetic in its order: the same bits as the one-call form.
struct KPart {
    int v[2][2];  // [sub-block i][word]: the 4-bit (Q5_K: 5-bit) codes as 4 bytes
    int sc[2], m[2];
    int bq8_offset, iq;  // iq = (iqs / 2) % 4
    float d, dmin;
};

inline KPart q4_k_pre(const uint8_t* b, int iqs) {
    KPart k;
    k.bq8_offset = 2 * ((iqs / 2) / 4);
    k.iq = (iqs / 2) % 4;
    const int* q4 = reinterpret_cast<const int*>(b + 16 + 16 * k.bq8_offset + 4 * k.iq);
    const int v0 = q4[0], v1 = q4[4];
    k_scales(b, k.bq8_offset, k.sc, k.m);
    for (int i = 0; i < 2; ++i) {
        k.v[i][0] = (v0 >> (4 * i)) & 0x0F0F0F0F;
        k.v[i][1] = (v1 >> (4 * i)) & 0x0F0F0F0F;
    }
    k.d = h2f(b);
    k.dmin = h2f(b + 2);
    return k;
}

inline float q4_k_dotp(const KPart& k, const uint8_t* q) {
    float sumf_d = 0.f, sumf_m = 0.f;
    for (int i = 0; i < 2; ++i) {
        const int* q8 = q8qs(q, k.bq8_offset + i) + k.iq;
        const float d8 = q8d(q, k.bq8_offset + i);
        const int dot1 = dp4a(k.v[i][1], q8[4], dp4a(k.v[i][0], q8[0], 0));
        const int dot2 = dp4a(0x01010101, q8[4], dp4a(0x01010101, q8[0], 0));
        sumf_d += d8 * (float)(dot1 * k.sc[i]);
        sumf_m += d8 * (float)(dot2 * k.m[i]);
    }
    return k.d * sumf_d - k.dmin * sumf_m;
}

inline float vec_dot_q4_k(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t*) {
    return q4_k_dotp(q4_k_pre(b, iqs), q);
}

inline KPart q5_k_pre(const uint8_t* b, int iqs) {
    KPart k;
    k.bq8_offset = 2 * ((iqs / 2) / 4);
    k.iq = (iqs / 2) % 4;
    const int* ql = reinterpret_cast<const int*>(b + 48 + 16 * k.bq8_offset + 4 * k.iq);
    const int* qh = reinterpret_cast<const int*>(b + 16 + 4 * k.iq);
    const int vl0 = ql[0], vl1 = ql[4];
    const int vh0 = qh[0] >> k.bq8_offset, vh1 = qh[4] >> k.bq8_offset;
    k_scales(b, k.bq8_offset, k.sc, k.m);
    for (int i = 0; i < 2; ++i) {
        k.v[i][0] = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
        k.v[i][1] = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
    }
    k.d = h2f(b);
    k.dmin = h2f(b + 2);
    return k;
}

// vec_dot_q5_K_q8_1 adds the two words in the other order than Q4_K (v0 last): kept as it was.
inline float q5_k_dotp(const KPart& k, const uint8_t* q) {
    float sumf_d = 0.f, sumf_m = 0.f;
    for (int i = 0; i < 2; ++i) {
        const int* q8 = q8qs(q, k.bq8_offset + i) + k.iq;
        const float d8 = q8d(q, k.bq8_offset + i);
        const int dot1 = dp4a(k.v[i][0], q8[0], dp4a(k.v[i][1], q8[4], 0));
        const int dot2 = dp4a(0x01010101, q8[0], dp4a(0x01010101, q8[4], 0));
        sumf_d += d8 * (float)(dot1 * k.sc[i]);
        sumf_m += d8 * (float)(dot2 * k.m[i]);
    }
    return k.d * sumf_d - k.dmin * sumf_m;
}

inline float vec_dot_q5_k(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t*) {
    return q5_k_dotp(q5_k_pre(b, iqs), q);
}

// The 8 nibbles of q4 through the IQ4_NL value table (rd::kv): the low nibbles as 4 int8 (x), the
// high ones (y). Tried on the B60 (IQ4_XS 12288×2048, µs per call): this 92, a select between two
// 64-bit constants 105, a 256-entry constant table of nibble pairs 100.
inline void iq4_values(uint32_t q4, int& x, int& y) {
    uint32_t lo = 0, hi = 0;
    for (int k = 0; k < 4; k++) {
        lo |= ((uint32_t)(int)rd::kv((q4 >> (8 * k)) & 15) & 255) << (8 * k);
        hi |= ((uint32_t)(int)rd::kv((q4 >> (8 * k + 4)) & 15) & 255) << (8 * k);
    }
    x = (int)lo;
    y = (int)hi;
}

// A part of an IQ4_XS block decoded once (the 8 words of values, the scale), then multiplied by
// each token's q8_1 with vec_dot_iq4_xs_q8_1's arithmetic in its order.
struct Iq4Part {
    int vx[4], vy[4];
    int ls;  // the 6-bit scale minus 32
    int qb;  // the q8_1 block, iqs / 4
    float d;
};

inline Iq4Part iq4_xs_pre(const uint8_t* b, int iqs) {
    // d @0, scales_h @2 (u16), scales_l @4 (4), qs @8 (128); blocks are 136 bytes (8-byte aligned)
    Iq4Part k;
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(b + 8);
    for (int j = 0; j < 4; ++j) iq4_values(qs[iqs + j], k.vx[j], k.vy[j]);
    const uint32_t scales_h = *reinterpret_cast<const uint16_t*>(b + 2);
    k.ls = (int)(((b[4 + iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4)) - 32;
    k.qb = iqs / 4;
    k.d = h2f(b);
    return k;
}

inline float iq4_xs_dotp(const Iq4Part& k, const uint8_t* q) {
    const int* u = q8qs(q, k.qb);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        sumi = dp4a(k.vx[j], u[j], sumi);
        sumi = dp4a(k.vy[j], u[j + 4], sumi);
    }
    sumi *= k.ls;
    return k.d * q8d(q, k.qb) * (float)sumi;
}

inline float vec_dot_iq4_xs(const uint8_t* b, const uint8_t* q, int iqs, const uint32_t*) {
    return iq4_xs_dotp(iq4_xs_pre(b, iqs), q);
}

// Per type: values and bytes per block, parts per block and 32-bit words of quants per part (vdr):
// part p of a block is iqs = vdr · p in ggml's numbering. `pre` decodes a part of a weight block once
// and `dotp` multiplies it by one token's q8_1, so a multi-token matvec (or the slots of one expert)
// decodes each part once for all its tokens; one token alone runs dotp(pre(...)), the same bits.
template <int T> struct Mv;
#define MV_PRE(T, QK, TS, PARTS, VDR, P, PRE, DOTP)                                      \
    template <> struct Mv<rd::T> {                                                      \
        static constexpr int qk = QK, ts = TS, parts = PARTS, vdr = VDR;                \
        static P pre(const uint8_t* b, int iqs, const uint32_t*) { return PRE(b, iqs); } \
        static float dotp(const P& p, const uint8_t* q) { return DOTP(p, q); }         \
    };
MV_PRE(Q6_K, 256, 210, 16, 2, Q6Part, q6_k_pre, q6_k_dotp)
MV_PRE(Q8_0, 32, 34, 4, 2, Q8Part, q8_0_pre, q8_0_dotp)
MV_PRE(Q4_0, 32, 18, 2, 2, Q40Part, q4_0_pre, q4_0_dotp)
MV_PRE(Q4_K, 256, 144, 16, 2, KPart, q4_k_pre, q4_k_dotp)
MV_PRE(Q5_K, 256, 176, 16, 2, KPart, q5_k_pre, q5_k_dotp)
MV_PRE(IQ4_XS, 256, 136, 8, 4, Iq4Part, iq4_xs_pre, iq4_xs_dotp)
#undef MV_PRE
#define MV_PRET(T, TS, PARTS, VDR, P, PRE, DOTP)                                               \
    template <> struct Mv<rd::T> {                                                            \
        static constexpr int qk = 256, ts = TS, parts = PARTS, vdr = VDR;                     \
        static P pre(const uint8_t* b, int iqs, const uint32_t* t) { return PRE(b, iqs, t); } \
        static float dotp(const P& p, const uint8_t* q) { return DOTP(p, q); }               \
    };
MV_PRET(IQ2_XXS, 66, 8, 2, GridPart, iq2_xxs_pre, iq2_xxs_dotp)
MV_PRET(IQ2_XS, 74, 8, 2, GridPart, iq2_xs_pre, iq2_two_scales_dotp)
MV_PRET(IQ2_S, 82, 8, 2, GridPart, iq2_s_pre, iq2_two_scales_dotp)
MV_PRET(IQ3_XXS, 98, 8, 2, GridPart, iq3_xxs_pre, iq3_xxs_dotp)
MV_PRET(IQ3_S, 110, 8, 2, GridPart, iq3_s_pre, iq3_s_dotp)
MV_PRET(IQ1_M, 56, 8, 1, Iq1mPart, iq1_m_pre, iq1_m_dotp)
#undef MV_PRET

// The fewest lanes per row of a type. 8 in general (Q6_K 248320×2048: 8 lanes 1009 µs, 16 1092);
// 32 for IQ4_XS (12288×2048: 8 lanes 92.5 µs, 16 83.6, 32 79.5; 8192×2048 64.7 → 56.9) and Q4_K
// (12288×2048 52.3 → 46.8, 8192×2048 36.5 → 33.4). Q5_K: no clear difference (±2 µs), 8. Not for
// the experts (expert-indexed forms use 8 for every type): Q4_K 2048×512 sorted 188 → 96 µs, 512×2048 99 → 79,
// verify pass of 8 tokens 42.7 → 37.2 ms, decode 71.0 → 72.3 tok/s.
constexpr int lane_floor(int t) { return (t == rd::IQ4_XS || t == rd::Q4_K) ? 32 : 8; }

}  // namespace mv

// x (tokens × cols f32, cols a multiple of 32) → q8_1 blocks in c->q8: a sub-group per block.
// The kept input (rsycl_q8_keep): quantized once into c->q8k, then reused by every matvec of the
// same x, rows and cols until rsycl_q8_release.
static int quantize_into(rsycl_ctx* c, const float* x, int tokens, int cols, uint8_t*& buf, size_t& cap);
static int quantize_q8_1(rsycl_ctx* c, const float* x, int tokens, int cols, uint8_t** out) {
    if (x == c->keep_x && tokens == c->keep_rows && cols == c->keep_cols) {
        if (!c->keep_ready) {
            if (quantize_into(c, x, tokens, cols, c->q8k, c->q8k_cap)) return 1;
            c->keep_ready = true;
        } else {
            c->q8_reused++;
        }
        *out = c->q8k;
        return 0;
    }
    if (quantize_into(c, x, tokens, cols, c->q8, c->q8_cap)) return 1;
    *out = c->q8;
    return 0;
}
// One q8_1 block (32 values, one per lane of the sub-group) of `xi` at float index `i`, written to `y`.
// The arithmetic of ggml's quantize_q8_1, shared by the standalone quantization and by the fused
// hyper-connection kernels below, so that both give the same bits.
static inline void q8_1_store(sycl::sub_group sg, uint8_t* y, size_t i, float xi) {
    const float amax = sycl::reduce_over_group(sg, sycl::fabs(xi), sycl::maximum<float>());
    const float d = amax / 127.0f;
    // The device division is not correctly rounded (OpenCL allows 2.5 ulp, and neither
    // -fp-model=precise nor a float_control pragma changes it): one correction step with
    // the exact residual (fma) gives IEEE's x / d, so round() takes the same side of a .5
    // as ggml's quantize_q8_1 and the host reference (without it: 1 value of 3840 in the
    // IQ3_XXS 9×768×5 case of tests/matvec.rs, one q8 step off).
    const float q0 = xi / d;
    const float qd = sycl::fma(sycl::fma(-q0, d, xi), 1.0f / d, q0);
    const int qv = amax == 0.0f ? 0 : (int)sycl::round(qd);
    const int sum = sycl::reduce_over_group(sg, qv, sycl::plus<int>());
    uint8_t* blk = y + (i / 32) * Q8_1_BYTES;
    reinterpret_cast<int8_t*>(blk)[4 + i % 32] = (int8_t)qv;
    if (i % 32 == 0) {
        uint16_t* ds = reinterpret_cast<uint16_t*>(blk);
        ds[0] = sycl::bit_cast<uint16_t>(sycl::half(d));
        ds[1] = sycl::bit_cast<uint16_t>(sycl::half(d * (float)sum));
    }
}

// Grows a q8_1 scratch buffer to `bytes` (a free drains the queue). 0 on success.
static int q8_reserve(rsycl_ctx* c, uint8_t*& buf, size_t& cap, size_t bytes) {
    if (bytes <= cap) return 0;
    if (buf) {
        c->q.wait();
        sycl::free(buf, c->q);
    }
    const size_t ncap = std::max(bytes, 2 * cap);
    buf = sycl::malloc_device<uint8_t>(ncap, c->q);
    if (!buf) {
        cap = 0;
        return 1;
    }
    cap = ncap;
    return 0;
}

static int quantize_into(rsycl_ctx* c, const float* x, int tokens, int cols, uint8_t*& buf, size_t& cap) {
    const size_t nblk = (size_t)tokens * cols / 32, bytes = nblk * Q8_1_BYTES;
    c->q8_quantized++;
    if (q8_reserve(c, buf, cap, bytes)) return 1;
    uint8_t* y = buf;
    rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(nblk * 32), sycl::range<1>(32)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t i = it.get_global_id(0);
            q8_1_store(it.get_sub_group(), y, i, x[i]);
        });
    }));
    return 0;
}

// Fused hyper-connection kernels (decode and short verification passes). They produce, besides
// their float outputs, the q8_1 copy that the integer-dot matvec reading that output would make, and
// register it as the kept input (rsycl_q8_keep, released by rsycl_q8_release), so the matvec's own
// quantization command is skipped. Same arithmetic as the separate commands (rsycl_hc modes 2 and 4,
// rsycl_rms_norm, quantize_into): same bits.
static inline float hcs_sigm(float v) { return 1.f / (1.f + sycl::exp(-v)); }
static inline float hcs_silu(float v) { return v / (1.f + sycl::exp(-v)); }

// res[t][s] += out[t] * 2σ(inject[t][s]) (rsycl_hc mode 4), then xn[t][s] = rms_norm(res[t][s]) * w[s]
// (rsycl_rms_norm over n·count rows of ne with `count` weight rows), then xn's q8_1 copy as the kept
// input of a matvec of `n` rows of count·ne columns. ne must be a multiple of 32.
int rsycl_hc_combine_norm_q8(rsycl_ctx* c, int n, int ne, int count, float eps, float* res, const float* out,
                             const float* inject, const float* w, float* xn) {
    if (ne % 32 != 0 || n <= 0) return 2;
    try {
        const size_t rows = (size_t)n * count, width = (size_t)ne * count;
        if (q8_reserve(c, c->q8k, c->q8k_cap, rows * ne / 32 * Q8_1_BYTES)) return 1;
        uint8_t* q8 = c->q8k;
        c->q8_quantized++;
        c->keep_x = xn;
        c->keep_rows = n;
        c->keep_cols = (int)width;
        c->keep_ready = true;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(rows * 256), sycl::range<1>(256)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const size_t row = it.get_group(0), base = row * (size_t)ne;
                const size_t t = row / count, s = row % count;
                const int lane = (int)it.get_local_id(0);
                const float g = 2.f * hcs_sigm(inject[t * count + s]);
                float sum = 0.f;
                for (int k = lane; k < ne; k += 256) {
                    const float v = res[base + k] + out[t * (size_t)ne + k] * g;
                    res[base + k] = v;
                    sum += v * v;
                }
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                const float scale = 1.f / sycl::sqrt(sum / (float)ne + eps);
                const float* wr = w + s * (size_t)ne;
                for (int k = lane; k < ne; k += 256) {
                    const float yv = res[base + k] * scale * wr[k];
                    xn[base + k] = yv;
                    q8_1_store(it.get_sub_group(), q8, base + k, yv);
                }
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

// The low-rank step of a layer mixer (rsycl_hc mode 2): lo2[t][r] = silu(x[t][r] / count) for the
// `low_rank` first outputs of the down matvec, inj[t][s] = x[t][low_rank + s] / count for the last
// `count` (written straight to `inj`, the layer's inject buffer), and the q8_1 copy of lo2 as the kept
// input of the up matvec. low_rank must be a multiple of 32 and down_rows = low_rank + count.
int rsycl_hc_low_q8(rsycl_ctx* c, int n, int count, int low_rank, const float* x, float* lo2, float* inj) {
    if (low_rank % 32 != 0 || n <= 0 || count > 32) return 2;
    try {
        const int down_rows = low_rank + count, nbl = low_rank / 32;
        if (q8_reserve(c, c->q8k, c->q8k_cap, (size_t)n * nbl * Q8_1_BYTES)) return 1;
        uint8_t* q8 = c->q8k;
        c->q8_quantized++;
        c->keep_x = lo2;
        c->keep_rows = n;
        c->keep_cols = low_rank;
        c->keep_ready = true;
        rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n * (nbl + 1) * 32), sycl::range<1>(32)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const size_t g = it.get_group(0);
                const size_t t = g / (nbl + 1);
                const int b = (int)(g % (nbl + 1)), lane = (int)it.get_local_id(0);
                if (b == nbl) {
                    if (lane < count) inj[t * count + lane] = x[t * down_rows + low_rank + lane] / (float)count;
                    return;
                }
                const size_t r = (size_t)b * 32 + lane;
                const float v = hcs_silu(x[t * down_rows + r] / (float)count);
                lo2[t * low_rank + r] = v;
                q8_1_store(it.get_sub_group(), q8, t * low_rank + r, v);
            });
        }));
        return 0;
    } catch (...) {
        return 1;
    }
}

int rsycl_mmvq_on(rsycl_ctx* c) { return c->mmvq ? 1 : 0; }

// y[t][r] = W[r] · x[t] with integer dot products. A row is handled by `lpr` lanes of each of `nw`
// sub-groups of a work-group (lpr · nw threads; a sub-group of 32 holds 32 / lpr rows); thread j of
// a row takes parts j, j + lpr · nw, … of the row (part p: block p / parts, iqs vdr·(p % parts)).
// The partial sums are added by a fixed butterfly over the lpr lanes, then over the sub-groups in
// order. lpr and nw depend on the shape only, never on the token count, so a token gets the same
// bits alone and in a batch (verification of drafted tokens). Up to 8 tokens per work-group.
// MODE 1 (MV_IDS): the expert-indexed form of rsycl_matvec_ids, one slot per work-group row: slot s
// multiplies matrix ids[s] (of `rows` × cols, stacked in wb) by x row s / xdiv into y row s.
// MODE 2 (MV_SORTED): the same products with the slots grouped by expert (rsycl_moe_sort: expert e owns
// perm[offs[e]..offs[e+1]), act lists the experts with slots), up to 8 slots of one expert per
// work-group, so an expert's matrix is read once for all the slots that chose it. Per slot the arithmetic is MV_IDS's (same lpr, nw and
// order), so a slot gets the same bits as alone.
enum { MV_DENSE = 0, MV_IDS = 1, MV_SORTED = 2 };
template <int T, int lpr, int nw, int MODE>
static int mmvq(rsycl_ctx* c, const uint8_t* wb, const float* x, float* y, int rows, int cols, int tokens,
                const uint32_t* tab, const uint32_t* ids, int xdiv, const uint32_t* offs = nullptr,
                const uint32_t* act = nullptr, int n_expert = 0, int chunks = 0) {
    using M = mv::Mv<T>;
    constexpr bool IDS = MODE == MV_IDS, SORTED = MODE == MV_SORTED;
    uint8_t* xq = nullptr;
    const int xrows = MODE != MV_DENSE ? (tokens - 1) / xdiv + 1 : tokens;
    if (quantize_q8_1(c, x, xrows, cols, &xq)) return 1;
    constexpr int NT = IDS ? 1 : 8, rps = 32 / lpr, stride = lpr * nw;
    const int nb = cols / M::qk, np = nb * M::parts;
    const size_t row_bytes = (size_t)nb * M::ts, xstride = (size_t)(cols / 32) * Q8_1_BYTES;
    // sorted: one row of work-groups per (listed expert, chunk of 8 of its slots)
    const size_t groups = SORTED ? (size_t)std::min(tokens, n_expert) * chunks : ((size_t)tokens + NT - 1) / NT,
                 wgs = ((size_t)rows + rps - 1) / rps;
    rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(nw > 1 ? (size_t)nw * 32 * NT : 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups, wgs * nw * 32), sycl::range<2>(1, (size_t)nw * 32)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const size_t g = it.get_group(0);
            const int li = (int)it.get_local_id(1), w = li / 32, lane = li % 32;
            const int rl = lane / lpr;  // row of the sub-group
            const size_t r = it.get_group(1) * rps + rl;
            const bool live = r < (size_t)rows;
            const int j = w * lpr + lane % lpr;
            int t0 = (int)g * NT, tn = sycl::min(NT, tokens - t0);
            size_t mat = IDS ? (size_t)ids[g] * rows : 0;
            const uint32_t* perm = SORTED ? ids : nullptr;
            if constexpr (SORTED) {
                // uniform over the work-group: returning skips no barrier
                const uint32_t ea = act[g / chunks];
                if (ea == RSYCL_NO_EXPERT) return;
                const int e = (int)ea, ch = (int)(g % chunks);
                const int cnt = (int)(offs[e + 1] - offs[e]);
                if (ch * NT >= cnt) return;
                t0 = (int)offs[e] + ch * NT;
                tn = sycl::min(NT, cnt - ch * NT);
                mat = (size_t)e * rows;
            }
            // the y row of token t of the work-group
            auto yrow = [&](int t) -> size_t { return SORTED ? perm[t0 + t] : (size_t)(t0 + t); };
            const uint8_t* wr = wb + (mat + (live ? r : 0)) * row_bytes;
            const uint8_t* xb = xq + (IDS ? (size_t)(g / xdiv) : SORTED ? 0 : (size_t)t0) * xstride;
            size_t xo[NT];  // q8_1 row offset of each token
            for (int t = 0; t < NT; t++)
                xo[t] = SORTED ? (t < tn ? (size_t)(perm[t0 + t] / xdiv) * xstride : 0) : (size_t)t * xstride;
            float acc[NT];
            for (int t = 0; t < NT; t++) acc[t] = 0.f;
            for (int p = j; p < np; p += stride) {
                const int kb = p / M::parts, iqs = M::vdr * (p % M::parts);
                const uint8_t* blk = wr + (size_t)kb * M::ts;
                const size_t qo = (size_t)kb * (M::qk / 32) * Q8_1_BYTES;
                const auto pw = M::pre(blk, iqs, tab);  // decoded once for the work-group's tokens
                for (int t = 0; t < NT; t++)
                    if (t < tn) acc[t] += M::dotp(pw, xb + xo[t] + qo);
            }
            for (int t = 0; t < NT; t++) {
                if (t >= tn) break;
                float v = acc[t];
                for (int m = lpr / 2; m > 0; m >>= 1) v += sycl::permute_group_by_xor(sg, v, m);
                acc[t] = v;
            }
            if constexpr (nw == 1) {
                if (live && lane % lpr == 0)
                    for (int t = 0; t < tn; t++) y[yrow(t) * rows + r] = acc[t];
                return;
            }
            if (lane % lpr == 0)
                for (int t = 0; t < tn; t++) part[((size_t)w * 32 + rl) * NT + t] = acc[t];
            sycl::group_barrier(it.get_group());
            if (w == 0 && lane < rps) {
                const size_t rr = it.get_group(1) * rps + lane;
                if (rr < (size_t)rows)
                    for (int t = 0; t < tn; t++) {
                        float v = 0.f;
                        for (int i = 0; i < nw; i++) v += part[((size_t)i * 32 + lane) * NT + t];
                        y[yrow(t) * rows + rr] = v;
                    }
            }
        });
    }));
    return 0;
}

template <int T, int MODE>
static int mmvq_any(rsycl_ctx* c, const uint8_t* wb, const float* x, float* y, int rows, int cols, int tokens,
                    const uint32_t* tab, const uint32_t* ids, int xdiv, int lpr, int nw, const uint32_t* offs = nullptr,
                    const uint32_t* act = nullptr, int n_expert = 0, int chunks = 0) {
#define MV_CASE(L, W) \
    if (lpr == L && nw == W)  \
        return mmvq<T, L, W, MODE>(c, wb, x, y, rows, cols, tokens, tab, ids, xdiv, offs, act, n_expert, chunks);
    MV_CASE(4, 1) MV_CASE(8, 1) MV_CASE(16, 1) MV_CASE(32, 1) MV_CASE(32, 2) MV_CASE(32, 4)
#undef MV_CASE
    return 2;
}

// Threads per row of mmvq (lpr lanes × nw sub-groups) for a shape: about 4 parts (8 words of
// quants) per thread (at least `floor` lanes), then fewer threads while the matrix still fills ~1100
// sub-groups, at most 4 sub-groups per row. Measured on the B60 in the decode profile (µs per call,
// float matvec → this): Q8_0 8192×256 19.8 → 11.5, 2048×512 11.1 → 6.6, 512×2048 9.2 → 7.3,
// 260×8192 16.4 → 11.9; Q6_K 248320×2048 1009 µs with 8 lanes (16: 1092), 2048×4096 19.6 with 16.
static void mmvq_shape(int parts, int rows, int floor, int& lpr, int& nw) {
    int t = floor;
    while (t * 2 <= parts / 4 && t < 128) t *= 2;
    while (t > floor && (size_t)rows * t / 32 > 1100) t /= 2;
    lpr = t < 32 ? t : 32;
    nw = t / lpr;
}

// The types with an integer-dot matvec (mmvq): the dense and the expert-indexed forms use the same
// list, and the tests (tests/matvec.rs) the same one for their q8_1 reference.
#define MMVQ_TYPES(X) X(Q8_0) X(Q4_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ4_XS) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ1_M)

// Integer-dot matvec, dense (ids == nullptr: tokens rows of x) or expert-indexed (tokens = slots, slot s
// multiplies expert ids[s] by x row s / xdiv); -1 for a type without one or when it is off (the caller
// keeps the float matvec). The shape rule of the expert form counts 8 slots (one token's experts),
// never the actual slot count, so a token gets the same bits in any batch. Measured on the B60
// (decode profile, µs per call, float → integer): IQ3_S 512×2048 28.8 → 24.2, 2048×512 33.8 → 26.6,
// IQ2_XXS 512×2048 68.3 → 20.0, IQ3_XXS 67.2 → 24.1, IQ2_S 26.2 → 20.9. The grids in local memory
// (copied per work-group of 4–8 sub-groups) gave nothing: 178 → 181 ms over 64 tokens.
static int mmvq_dispatch(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* ids, int rows,
                         int cols, int tokens, int xdiv, const uint32_t* tables, const uint32_t* offs = nullptr,
                         const uint32_t* act = nullptr, int n_expert = 0, int chunks = 0) {
    if (!c->mmvq || cols % 32 != 0) return -1;
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    int lpr, nw;
    try {
        switch (type) {
#define MV_DISPATCH(T)                                                                                      \
    case rd::T: {                                                                                           \
        using M = mv::Mv<rd::T>;                                                                            \
        if (cols % M::qk != 0) return -1;                                                                   \
        mmvq_shape(cols / M::qk * M::parts, ids ? rows * 8 : rows, ids ? 8 : mv::lane_floor(rd::T), lpr, nw); \
        if (offs)                                                                                           \
            return mmvq_any<rd::T, MV_SORTED>(c, wb, x, y, rows, cols, tokens, tables, ids, xdiv, lpr, nw,  \
                                              offs, act, n_expert, chunks);                                 \
        return ids ? mmvq_any<rd::T, MV_IDS>(c, wb, x, y, rows, cols, tokens, tables, ids, xdiv, lpr, nw)   \
                   : mmvq_any<rd::T, MV_DENSE>(c, wb, x, y, rows, cols, tokens, tables, nullptr, 1, lpr, nw); \
    }
            MMVQ_TYPES(MV_DISPATCH)
#undef MV_DISPATCH
            default: return -1;
        }
    } catch (...) {
        return 1;
    }
}

void rsycl_q8_keep(rsycl_ctx* c, const float* x, int rows, int cols) {
    c->keep_x = x;
    c->keep_rows = rows;
    c->keep_cols = cols;
    c->keep_ready = false;
}
void rsycl_q8_release(rsycl_ctx* c) {
    c->keep_x = nullptr;
    c->keep_ready = false;
}
void rsycl_q8_stats(rsycl_ctx* c, uint64_t* quantized, uint64_t* reused) {
    *quantized = c->q8_quantized;
    *reused = c->q8_reused;
}
int rsycl_mmvq_ids(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* ids, int rows,
                   int cols, int slots, int xdiv, const uint32_t* tables) {
    return mmvq_dispatch(c, type, w, x, y, ids, rows, cols, slots, xdiv, tables);
}
int rsycl_mmvq_sorted(rsycl_ctx* c, int type, const void* w, const float* x, float* y, const uint32_t* perm,
                      const uint32_t* offs, const uint32_t* act, int rows, int cols, int slots, int xdiv,
                      int n_expert, int max_count, const uint32_t* tables) {
    if (slots <= 0) return 0;
    if (!perm || !offs || !act || n_expert <= 0 || max_count <= 0) return 2;
    return mmvq_dispatch(c, type, w, x, y, perm, rows, cols, slots, xdiv, tables, offs, act, n_expert,
                         (max_count + 7) / 8);
}

// One work-group of one sub-group (32 lanes) per (token, row), or of several per row (split-K, above); lane l takes blocks l, l+32, ...
// and the sub-group reduces the partial sums (the same shape as the Vulkan matvec). The decoding
// is rd::lane_sum_t, shared with the host stub.
int rsycl_matvec(rsycl_ctx* c, int type, const void* w, const float* x, float* y, int rows, int cols,
                 int tokens, const uint32_t* tables) {
    if (type < 0 || type >= rd::N_TYPES || cols % rd::block_vals(type) != 0) return 2;
    const int nb = cols / rd::block_vals(type);
    const size_t row_bytes = (size_t)nb * rd::block_bytes(type);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    try {
        const int rc = mmvq_dispatch(c, type, wb, x, y, nullptr, rows, cols, tokens, 1, tables);
        if (rc >= 0) return rc;
        const int split = splitk_ways(rows, nb);
        const int per = (nb + split - 1) / split;
        if (tokens > 1 && split > 1) {
            // Split-K with several tokens: the same runs of blocks and the same order of the partial
            // sums as the one-token split-K below, so a token gets bit for bit the result it gets alone
            // (the verification pass of speculative decoding must agree with the plain decode).
            const bool wide = tokens > 4;
            const int nt = wide ? 8 : 4;
            const size_t groups = ((size_t)tokens + nt - 1) / nt;
            rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> part(sycl::range<1>((size_t)split * 8), h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(groups, (size_t)rows * split * 32),
                                      sycl::range<2>(1, (size_t)split * 32)),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                        const size_t g = it.get_group(0), r = it.get_group(1);
                        const int li = (int)it.get_local_id(1), sg = li / 32, lane = li % 32;
                        const int t0 = (int)g * nt, tn = sycl::min(nt, tokens - t0);
                        const int b0 = sg * per, bn = sycl::max(0, sycl::min(per, nb - b0));
                        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        if (bn > 0) {
                            const uint8_t* wr = wb + r * row_bytes + (size_t)b0 * rd::block_bytes(type);
                            const float* xr = x + (size_t)t0 * cols + (size_t)b0 * rd::block_vals(type);
                            if (wide)
                                rd::lane_sum_nt<8>(type, wr, tables, xr, (size_t)cols, tn, bn, lane, 32, acc);
                            else
                                rd::lane_sum_nt<4>(type, wr, tables, xr, (size_t)cols, tn, bn, lane, 32, acc);
                        }
                        for (int t = 0; t < tn; t++) {
                            const float v = sycl::reduce_over_group(it.get_sub_group(), acc[t], sycl::plus<float>());
                            if (lane == 0) part[sg * 8 + t] = v;
                        }
                        sycl::group_barrier(it.get_group());
                        if (li < tn) {
                            float v = 0.f;
                            for (int i = 0; i < split; i++) v += part[i * 8 + li];
                            y[(size_t)(t0 + li) * rows + r] = v;
                        }
                    });
            }));
            return 0;
        }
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
        if (split > 1) {
            // Split-K: `split` sub-groups per row, each on a contiguous run of blocks; the partial
            // sums are added in sub-group order through local memory (deterministic).
            rsycl_rec(c, c->q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> part(sycl::range<1>((size_t)split), h);
                h.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>((size_t)rows * split * 32), sycl::range<1>((size_t)split * 32)),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                        const size_t r = it.get_group(0);
                        const int sg = (int)it.get_local_id(0) / 32, lane = (int)it.get_local_id(0) % 32;
                        const int b0 = sg * per, bn = sycl::max(0, sycl::min(per, nb - b0));
                        // the decoding of the several-token kernel (NT = 1), so both round alike
                        float acc = 0.f;
                        if (bn > 0)
                            rd::lane_sum_nt<1>(type, wb + r * row_bytes + (size_t)b0 * rd::block_bytes(type), tables,
                                               x + (size_t)b0 * rd::block_vals(type), (size_t)cols, 1, bn, lane, 32, &acc);
                        acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
                        if (lane == 0) part[sg] = acc;
                        sycl::group_barrier(it.get_group());
                        if (it.get_local_id(0) == 0) {
                            float v = 0.f;
                            for (int i = 0; i < split; i++) v += part[i];
                            y[r] = v;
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
                    float acc = 0.f;
                    rd::lane_sum_nt<1>(type, wb + r * row_bytes, tables, x + t * (size_t)cols, (size_t)cols, 1, nb, lane, 32, &acc);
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
const char* rsycl_device_backend(int i) { return i == 0 ? "host" : nullptr; }
int rsycl_device_mem(int, unsigned long long*, unsigned long long*) { return 1; }
rsycl_ctx* rsycl_ctx_new(int device, int) { return device == 0 ? new rsycl_ctx{} : nullptr; }
void rsycl_set_mmvq(rsycl_ctx*, int) {}
int rsycl_graph_begin(rsycl_ctx*, int) { return 1; }
int rsycl_hc_combine_norm_q8(rsycl_ctx*, int, int, int, float, float*, const float*, const float*, const float*, float*) { return 3; }
int rsycl_hc_low_q8(rsycl_ctx*, int, int, int, const float*, float*, float*) { return 3; }
int rsycl_mmvq_on(rsycl_ctx*) { return 0; }
void rsycl_q8_keep(rsycl_ctx*, const float*, int, int) {}
int rsycl_mmvq_sorted(rsycl_ctx*, int, const void*, const float*, float*, const uint32_t*, const uint32_t*,
                      const uint32_t*, int, int, int, int, int, int, const uint32_t*) {
    return -1;
}
void rsycl_q8_release(rsycl_ctx*) {}
void rsycl_q8_stats(rsycl_ctx*, uint64_t* a, uint64_t* b) { *a = *b = 0; }
int rsycl_graph_end(rsycl_ctx*) { return -1; }
int rsycl_graph_replay(rsycl_ctx*, int, int) { return 1; }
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

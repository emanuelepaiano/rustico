// Flat C interface of the SYCL library of rustico (ADR-005, decision 2). No SYCL type crosses it.
// The same interface is implemented twice in rsycl.cpp: with SYCL (built by icpx) and, when no
// oneAPI is installed, as a plain C++ stub on the host, so the Rust side and the tests run
// anywhere. rsycl_is_stub() tells which one is linked.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct rsycl_ctx rsycl_ctx;

int rsycl_is_stub(void);
// Number of GPU devices (0 with the stub: it exposes one fake "host" device at index 0).
int rsycl_device_count(void);
// Name of device `i` (static storage), or NULL.
const char* rsycl_device_name(int i);
// Runtime backend of device `i` ("OpenCL", "Level Zero", "other"; "host" for the stub), or NULL.
// The same card shows up once per backend: with oneAPI's environment the B60 is listed twice.
const char* rsycl_device_backend(int i);
// Shared q8_1 input: the caller promises that x (rows × cols floats) is not written until
// rsycl_q8_release; the integer-dot matvecs that read it then quantize it once. Counters for tests.
void rsycl_q8_keep(rsycl_ctx* c, const float* x, int rows, int cols);
// Fused hyper-connection steps with the q8_1 copy of their output registered as the kept input (see rsycl.cpp).
int rsycl_hc_combine_norm_q8(rsycl_ctx* c, int n, int ne, int count, float eps, float* res, const float* out,
                             const float* inject, const float* w, float* xn);
int rsycl_hc_low_q8(rsycl_ctx* c, int n, int count, int low_rank, const float* x, float* lo2, float* inj);
int rsycl_mmvq_on(rsycl_ctx* c);
void rsycl_q8_release(rsycl_ctx* c);
void rsycl_q8_stats(rsycl_ctx* c, uint64_t* quantized, uint64_t* reused);
// Graph probe (measurement only): the commands enqueued after begin are recorded into a SYCL graph
// instead of running, up to `limit` of them (0: all until end; the rest then runs eagerly); end
// finalizes it and returns its node count (-1 on error); replay runs it n times. Level Zero only.
int rsycl_graph_begin(rsycl_ctx* c, int limit);
int rsycl_graph_end(rsycl_ctx* c);
int rsycl_graph_replay(rsycl_ctx* c, int n, int wait_each);
// Total and free device memory in bytes (free is 0 when the driver does not report it).
// Returns 0 on success, non-zero for an unknown device.
int rsycl_device_mem(int i, unsigned long long* total, unsigned long long* free);

// flags: RSYCL_PROFILE = queue with device timestamps (see rsycl_prof_*).
#define RSYCL_PROFILE 1
rsycl_ctx* rsycl_ctx_new(int device, int flags);
// Integer-dot matvec (q8_1 activations) on (1) or off (0, exact float products) for this context.
void rsycl_set_mmvq(rsycl_ctx*, int on);
void rsycl_ctx_free(rsycl_ctx*);

// Device (USM) memory. Return NULL on failure.
void* rsycl_alloc(rsycl_ctx*, size_t bytes);
void rsycl_free(rsycl_ctx*, void*);
int rsycl_upload(rsycl_ctx*, void* dst, const void* src, size_t bytes);
int rsycl_download(rsycl_ctx*, void* dst, const void* src, size_t bytes);
int rsycl_wait(rsycl_ctx*);
// Enqueues a copy of `bytes` host bytes to `dst` and returns without waiting: the bytes go first to a
// pinned staging ring (so `src` may be freed at once); the device copy runs in queue order. Copies
// larger than a quarter of the ring (RSYCL_STAGE_BYTES) are blocking, like rsycl_upload.
#define RSYCL_STAGE_BYTES (8u << 20)
int rsycl_upload_async(rsycl_ctx*, void* dst, const void* src, size_t bytes);
// Times the staging ring wrapped (each wrap drains the queue once).
uint64_t rsycl_stage_wraps(rsycl_ctx*);
// Device-timestamp profile (contexts made with RSYCL_PROFILE; no-ops otherwise). prof_tag gives `tag`
// to the commands enqueued since the previous tag and returns how many events are kept;
// prof_collect waits for the queue, then writes up to `max` records of 4 words (tag, submit, start,
// end; device ns) in queue order, drops them and returns how many it wrote.
size_t rsycl_prof_tag(rsycl_ctx*, int32_t tag);
size_t rsycl_prof_collect(rsycl_ctx*, uint64_t* out, size_t max);

// y[t * rows + r] = sum_c W[r][c] * x[t * cols + c] for `tokens` rows of x. `type` is the
// rd::Type of cpp/dequant.h (0 f32, 1 f16, 2 bf16, 3 q8_0, 4 q4_k, 5 q5_k, 6 q6_k, 7 iq4_xs,
// 8 iq2_xxs, 9 iq2_xs, 10 iq2_s, 11 iq3_xxs, 12 iq3_s, 13 iq1_s, 14 iq1_m, 15 q4_0), W in the GGUF layout,
// `tables` the device copy of rustico_quant::iq_buffer (8480 words; may be NULL for non-IQ types).
// cols must be a multiple of the type's block values. Returns 0 on success.
// One token on a matrix with few rows splits each row over several sub-groups (split-K) so that about
// RSYCL_SPLITK_TARGET sub-groups run; env RUSTICO_SYCL_SPLITK overrides the target (0: off).
#define RSYCL_SPLITK_TARGET 1024
int rsycl_matvec(rsycl_ctx*, int type, const void* w, const float* x, float* y, int rows, int cols,
                 int tokens, const uint32_t* tables);


// ---- kernels of the model blocks (cpp/blocks.cpp; ports of crates/rustico-vulkan/shaders) --------
// All take device (USM) pointers, enqueue on the in-order queue and return immediately (0 = ok);
// with the host stub they return 3. f32 activations unless noted.
int rsycl_copy(rsycl_ctx*, void* dst, const void* src, size_t bytes);
int rsycl_zero(rsycl_ctx*, void* dst, size_t bytes);
// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w[r % w_rows]; w_rows == 0: no scale. One row = ncols.
int rsycl_rms_norm(rsycl_ctx*, const float* x, const float* w, float* y, int rows, int ncols, int w_rows, float eps);
int rsycl_swiglu(rsycl_ctx*, const float* g, const float* u, float* o, int n);
// Inkling2 fused gate|up SiTU: gu is [slots, 2*ff], o is [slots, ff].
int rsycl_situ_split(rsycl_ctx*, const float* gu, float* o, int slots, int ff, float beta, float lb);
// Dedicated Inkling2 / Inkling2-Loop GPU kernels (cpp/inkling2.cpp).
int rsycl_ink_depth_mix(rsycl_ctx*, const float* blocks_ring, int n_blocks, const float* cur,
                        const float* query, float* out, int n_queries, int t, int e, int block_stride);
int rsycl_ink_concat_norm(rsycl_ctx*, const float* cur, const float* msg, float* out, int t, int e);
int rsycl_ink_control_apply(rsycl_ctx*, const float* cur, const float* msg, const float* gain,
                            const float* forget, float* out, int n);
int rsycl_ink_shortconv(rsycl_ctx*, const float* cur, const float* weight, const float* dyn_taps,
                        float* state, float* out, int n_ch, int n_heads, int n_conv, int t);
int rsycl_ink_clip_tau(rsycl_ctx*, float* x, const float* scale, float threshold, int pos0,
                       int log_floor, float log_alpha, int apply_tau, int head_dim, int n_head, int t);
int rsycl_ink_kv_store(rsycl_ctx*, const float* k, const float* v, float* k_cache, float* v_cache,
                       int pos0, int kv_dim, int t);
int rsycl_ink_rel_attn(rsycl_ctx*, const float* q, const float* k_cache, const float* v_cache,
                       const float* rel, const float* rel_bias, const float* sinks, const float* gate,
                       float* out, int pos0, int nh, int nkv, int hd, int n_rel, int extent,
                       int swa_win, int t);
int rsycl_ink_sigmoid_topk(rsycl_ctx*, const float* logits, const float* bias, uint32_t* ids,
                           float* wts, int n_exp, int n_used, float scale, int t);
int rsycl_ink_add(rsycl_ctx*, const float* x, float* y, int n);
int rsycl_ink_softcap(rsycl_ctx*, float* x, float cap, int n);
int rsycl_ink_steer(rsycl_ctx*, float* x, const float* dir, float scale, int mode, int t, int e);
// NeoX / M-RoPE in place on x (tokens x heads x head_dim); pos = 4 int32 per token.
int rsycl_rope(rsycl_ctx*, float* x, const int32_t* pos, int tokens, int heads, int head_dim, int n_dims,
               float theta_scale, int s0, int s1, int s2, int s3, int interleaved);
// Elementwise parts of the hyper-connections (see hc.comp for the modes).
int rsycl_hc(rsycl_ctx*, int mode, int n, int ne, int count, int low_rank, int down_rows, const float* x,
             const float* y, float* o, float* o2);
// Fused HC combine + per-stream RMSNorm without q8_1 side-effects (for DpasI8 path, S2.3).
int rsycl_hc_combine_norm(rsycl_ctx*, int n, int ne, int count, float eps, float* res, const float* out,
                          const float* inject, const float* w, float* xn);
// `snap` (or null): the state after every token (n x state size), for the speculative rollback.
int rsycl_dn_conv(rsycl_ctx*, const float* qkvz, const float* w, float* st, float* o, int n, int ch, int stride, int k,
                  float* snap);
int rsycl_dn_l2(rsycl_ctx*, float* x, int heads, int hd, int ch, float eps, int n);
// Lazy-commit DeltaNet recurrence: replays `prev_n` logged tokens (`prev_conv`/`prev_ba`, no output)
// onto `ssm`, then runs `n` tokens (`conv`/`ba`) writing outputs to `o`; writes final `ssm` iff
// `write_ssm != 0` (when `write_ssm == 0 && prev_n > 0`, writes the state committed after `prev_n`).
int rsycl_dn_delta(rsycl_ctx*, const float* conv, const float* ba, const float* dt_bias, const float* a, float* ssm,
                   float* o, int n, int n_v, int n_k, int hd, int ch, int qk, const float* prev_conv,
                   const float* prev_ba, int prev_n, int write_ssm);
// Fused S2.1 DeltaNet conv1d + SiLU + per-head L2 norm on Q/K (+ optional conv snapshot & log_conv write).
int rsycl_dn_conv_l2(rsycl_ctx*, const float* qkvz, const float* w, float* st, float* o, float* log_conv, int n,
                     int ch, int stride, int k, int qk_heads, int hd, float eps, float* snap);
// Fused S2.1 DeltaNet lazy recurrence + RMSNorm + SiLU(z) gate (+ optional log_ba copy) directly into `normed`.
int rsycl_dn_delta_norm_gate(rsycl_ctx*, const float* conv, const float* ba, const float* qkvz, const float* dt_bias,
                             const float* a, const float* norm_w, float* ssm, float* normed, float* log_ba, int n,
                             int n_v, int n_k, int hd, int ch, int qk, int stride, float eps, const float* prev_conv,
                             const float* prev_ba, int prev_n, int write_ssm);
int rsycl_dn_gate(rsycl_ctx*, float* y, const float* z, int n, int vd, int stride, int off);
int rsycl_qsa_split(rsycl_ctx*, const float* qg, const float* w, float* q, float* gate, int n_head, int hd, float eps, int n);
// Fused S2.2 QSA prep: qsa_split+rope(q) + rms_norm+rope(k)->k_dst + copy(v)->v_dst + copy(iraw)->raw_dst.
// `kvi` holds contiguous per-token rows `[k (kvd) | v (kvd) | iraw (ihd)]` (stride `kvi_stride`).
int rsycl_qsa_prep(rsycl_ctx*, const float* qg, const float* q_norm, const float* kvi, const float* k_norm,
                   const int32_t* pos, float* q, float* gate, float* k_dst, float* v_dst, float* raw_dst, int n_head,
                   int n_kv, int hd, int ihd, int kvi_stride, int pos0, int n_dims, float theta_scale, int s0, int s1,
                   int s2, int s3, int interleaved, float eps, int n);
int rsycl_qsa_pool(rsycl_ctx*, const float* raw, const float* w, float* o, int first, int kpool, int ihd, float eps, int blocks);
int rsycl_qsa_scores(rsycl_ctx*, const float* q, const float* pooled, float* scores, int pos0, int idx_heads, int ihd,
                     int kpool, int nbmax, int n);
int rsycl_qsa_select(rsycl_ctx*, float* scores, uint32_t* cells, uint32_t* count, int pos0, int kpool, int top_k,
                     int nbmax, int stride, int n);
// Attention in nsplit parts per token (part: n·n_head·nsplit·(hd + 2) floats), then their merge.
// When `dense_pos0 >= 0`, `cells` and `count` may be NULL and token `t` attends positions `0 .. dense_pos0 + t`.
int rsycl_qsa_attend(rsycl_ctx*, const float* q, const float* kc, const float* vc, const uint32_t* cells,
                     const uint32_t* count, const float* gate, float* o, float* part, int n_head, int n_kv, int hd,
                     int stride, int nsplit, int n, int dense_pos0);
int rsycl_moe_route(rsycl_ctx*, const float* logits, uint32_t* ids, float* wts, int n_expert, int n_used, int n);
// Per row of `x` (`rows × cols`) and chunk `p` of `chunk` columns: the `k` (≤ 32) best of the chunk
// into `vals` / `ids` at `(row × chunks + p) × k`, best first, ties to the lower column; unused
// slots get id UINT32_MAX. One work-group per (row, chunk).
int rsycl_topk_parts(rsycl_ctx*, const float* x, float* vals, uint32_t* ids, int cols, int rows, int chunk, int k);
// Per row of `x` (`rows × cols`): argmax (ties to lower column) reduced completely on device.
// `part_vals` / `part_ids` hold `rows × ceil(cols / chunk)` partials; `out_pairs` receives `rows`
// packed `(uint32_t id, uint32_t float_bits)` pairs (8 bytes/row) for a single tiny D2H read.
int rsycl_argmax_rows(rsycl_ctx*, const float* x, float* part_vals, uint32_t* part_ids, uint32_t* out_pairs,
                      int cols, int rows, int chunk);
// Expert-indexed matvec: slot s uses expert ids[s] of `rows x cols` matrices stacked in w, and x row s / xdiv.
int rsycl_matvec_ids(rsycl_ctx*, int type, const void* w, const float* x, float* y, const uint32_t* ids, int rows,
                     int cols, int slots, int xdiv, const uint32_t* tables);
int rsycl_moe_combine(rsycl_ctx*, const float* o, const float* wts, const float* sh, const float* gl, float* y,
                      int n_embd, int n_used, int has_shared, int n);
int rsycl_eg_gate(rsycl_ctx*, const float* key, const float* res, const float* wk, const float* wq, float* gate,
                  int ne, int count, float eps, int n);
int rsycl_eg_mul(rsycl_ctx*, const float* value, const float* gate, float* o, int n, int ne, int count);
int rsycl_eg_conv(rsycl_ctx*, const float* x, const float* gated, const float* w, float* hist, float* res, int n,
                  int width, int k, int h, int dil, float* snap);


// ---- tiled products for the prefill (cpp/gemm.cpp) ------------------------------------------------
// Same result as rsycl_matvec for many tokens, much faster: cols must be a multiple of 32 and of the
// type's block values. Returns 0 on success.
int rsycl_gemm(rsycl_ctx*, int type, const void* w, const float* x, float* y, int rows, int cols, int tokens,
               const uint32_t* tables);
// Expert-indexed product on tokens grouped by expert (rsycl_moe_sort): expert e owns the slots
// perm[offs[e]..offs[e+1]); slot s reads x row s / xdiv and writes y row s. `max_count` bounds the slots of
// one expert (the batch size).
int rsycl_gemm_ids(rsycl_ctx*, int type, const void* w, const float* x, float* y, const uint32_t* perm,
                   const uint32_t* offs, int rows, int cols, int max_count, int xdiv, int n_expert,
                   const uint32_t* tables);
#define RSYCL_NO_EXPERT 0xffffffffu
// Counting sort of `slots` expert ids (< n_expert <= 1024): perm = slots grouped by expert, offs[n_expert + 1];
// act (optional, min(slots, n_expert) entries) = the experts with slots in order, then RSYCL_NO_EXPERT.
int rsycl_moe_sort(rsycl_ctx*, const uint32_t* ids, uint32_t* perm, uint32_t* offs, uint32_t* act, int slots,
                   int n_expert);
// rsycl_matvec_ids on slots grouped by expert (rsycl_moe_sort with act), each expert's matrix read once
// for up to 8 of its slots; the same bits per slot as rsycl_matvec_ids. `max_count` bounds the slots of
// one expert. -1 when the type has no integer-dot matvec (use rsycl_matvec_ids).
int rsycl_mmvq_sorted(rsycl_ctx*, int type, const void* w, const float* x, float* y, const uint32_t* perm,
                      const uint32_t* offs, const uint32_t* act, int rows, int cols, int slots, int xdiv,
                      int n_expert, int max_count, const uint32_t* tables);

// Vision transformer (cpp/vision.cpp, plan V1): f32 kernels of the Qwen3-VL tower.
int rsycl_vit_convert(rsycl_ctx*, const void* src, int ty, float* dst, size_t n, int add);
int rsycl_vit_linear(rsycl_ctx*, const float* x, const float* w, const float* b, float* y, int n, int k, int m);
int rsycl_vit_layernorm(rsycl_ctx*, const float* x, const float* w, const float* b, float* out, int rows, int e, float eps);
int rsycl_vit_rmsnorm(rsycl_ctx*, const float* x, const float* w, float* out, int rows, int e, float eps);
int rsycl_vit_swiglu(rsycl_ctx*, float* up, const float* gate, size_t n);
int rsycl_vit_to_half(rsycl_ctx*, const void* src, int ty, void* dst, size_t n);
int rsycl_vit_linear_xmx(rsycl_ctx*, const void* x, const void* w, const float* b, float* y, int n, int k, int m);
int rsycl_vit_gelu(rsycl_ctx*, float* x, size_t n);
int rsycl_vit_gelu_erf(rsycl_ctx*, float* x, size_t n);
int rsycl_vit_add(rsycl_ctx*, float* y, const float* x, size_t n);
int rsycl_vit_mul_row(rsycl_ctx*, float* x, const float* s, int rows, int e);
int rsycl_vit_pack_qkv(rsycl_ctx*, const float* q, const float* k, const float* v, float* qkv, int n, int e);
int rsycl_vit_rope(rsycl_ctx*, float* qkv, const float* rope, int n, int heads, int hd);
int rsycl_vit_rope_norm(rsycl_ctx*, float* qkv, const float* rope, int n, int heads, int hd);
int rsycl_vit_attention(rsycl_ctx*, const float* qkv, float* out, int n, int heads, int hd, float scale);
int rsycl_vit_merge_patches(rsycl_ctx*, const float* src, float* dst, int nx, int ny, int merge, int e);

// Load-time repacking + ESIMD XMX/DPAS bf16 kernels (cpp/dpas.cpp, Fase 1).
// Repacks a GGUF matrix (`rows x cols`) into per-row symmetric int8 VNNI [128 k x 16 n] tiles
// (`n_pad = ceil(rows/16)*16`, `w_dst`: n_pad*cols bytes, `scale_dst`: n_pad floats).
int rsycl_repack_i8(rsycl_ctx*, int type, const void* w_src, int8_t* w_dst, float* scale_dst, int rows, int cols,
                    const uint32_t* tables);
// ESIMD xmx::dpas<8, M> bf16 matmul on repacked int8 weights (`tokens` rows of f32 `x` -> `y`).
// Bit-identical per row across tokens = 1..8 (fixed K-split per shape).
int rsycl_dpas_i8(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* x, float* y, int rows, int cols,
                  int tokens, int stream_l2);
// Repacks a GGUF matrix (`rows x cols`, e.g. F32 MoE router) into bf16 VNNI [128 k x 16 n] tiles.
int rsycl_repack_bf16(rsycl_ctx*, int type, const void* w_src, void* w_dst, int rows, int cols, const uint32_t* tables);
// ESIMD xmx::dpas<8, M> bf16 matmul on repacked bf16 weights (zero conversion, zero scale, bit-identical M=1..8).
int rsycl_dpas_bf16(rsycl_ctx*, const void* w_vnni, const float* x, float* y, int rows, int cols, int tokens);
// Fused HC down projection + `/count` + SiLU (`[0..low_rank)`) + direct `inject` store (`[low_rank..rows)`).
int rsycl_hc_down_dpas(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* xn, float* lo2,
                       float* inj_out, int rows, int cols, int low_rank, int count, int tokens);
// Fused HC up projection + sigmoid gate + stream mix across `count` streams directly into `y` (zero `gate` buffer).
int rsycl_hc_up_mix_dpas(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* lo2, const float* xn,
                         float* y, int ne, int count, int low_rank, int tokens);

// Fused MoE ESIMD XMX/DPAS bf16 kernels (cpp/moe_dpas.cpp, Fase 1 S1.4).
#define RSYCL_MOE_ROUTE_BYTES 4096
int rsycl_repack_moe_q4_0(rsycl_ctx*, const void* src_q4_0, void* dst_blobs, int n_expert, int rows, int cols,
                          int dst_total_rows, int dst_row_off, int g32, size_t expert_stride, size_t codes_off,
                          size_t scales_off);
int rsycl_moe_route_pack(rsycl_ctx*, const float* logits, const float* x, const float* shared_gate_w, float* wts,
                         float* gl, void* route_buf, int n_expert, int n_used, int n_embd, int n);
int rsycl_moe_dpas_gu(rsycl_ctx*, const float* x, const void* blobs, const int8_t* sgu_w, const float* sgu_sc,
                      const void* route_buf, float* h_out, float* sh_h_out, int n, int n_used, int H, int I, int SI,
                      int has_shared, int g32, size_t expert_stride, size_t gu_codes_off, size_t gu_scales_off);
int rsycl_moe_dpas_dn(rsycl_ctx*, const float* h_in, const float* sh_h_in, const void* blobs, const int8_t* sdn_w,
                      const float* sdn_sc, const void* route_buf, float* out, float* sh_out, int n, int n_used, int H,
                      int I, int SI, int has_shared, int g32, size_t expert_stride, size_t dn_codes_off,
                      size_t dn_scales_off);

// Two-stage lm_head (W4G128 shortlist + exact rescore argmax, cpp/lm_head.cpp, Fase 2 S2.4).
int rsycl_repack_lm_head_w4(rsycl_ctx*, int type, const void* w_src, void* codes_dst, void* scales_dst, int rows,
                            int cols, const uint32_t* tables);
int rsycl_lm_head_w4_tilemax(rsycl_ctx*, const void* codes, const void* scales, const float* x, float* tile_max,
                             int rows, int cols, int tokens);
int rsycl_lm_head_top_tiles(rsycl_ctx*, const float* tile_max, uint32_t* top_tiles, int tiles, int top_t, int rows);
int rsycl_lm_head_rescore_argmax(rsycl_ctx*, int type, const void* w_raw, const float* x, const uint32_t* top_tiles,
                                 float* part_vals, uint32_t* part_ids, uint32_t* out_pairs, int rows, int cols,
                                 int top_t, int tokens, const uint32_t* tables);
int rsycl_lm_head_rescore_cands(rsycl_ctx*, int type, const void* w_raw, const float* x, const uint32_t* top_tiles,
                                uint32_t* out_pairs, int rows, int cols, int top_t, int tokens, const uint32_t* tables);
int rsycl_lm_head_w4_draft_argmax(rsycl_ctx*, const void* codes, const void* scales, const float* x, float* part_vals,
                                  uint32_t* part_ids, uint32_t* out_pairs, int rows, int cols, int draft_tiles,
                                  int special_tile0, int special_tiles);
int rsycl_lm_head_w4_draft_topk(rsycl_ctx*, const void* codes, const void* scales, const float* x, float* tile_max,
                                uint32_t* top_tiles, uint32_t* out_pairs, int rows, int cols, int draft_tiles,
                                int special_tile0, int special_tiles, int top_t);

// High-M ESIMD XMX/DPAS prefill kernels (cpp/prefill.cpp, librsycl_xl.so -doubleGRF, Fase 3 S3.1).
int rsycl_dpas_i8_prefill(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* x, float* y, int rows,
                          int cols, int tokens);
int rsycl_hc_down_dpas_prefill(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* xn, float* lo2,
                               float* inj_out, int rows, int cols, int low_rank, int count, int tokens);
int rsycl_hc_up_mix_dpas_prefill(rsycl_ctx*, const int8_t* w_vnni, const float* scale, const float* lo2,
                                 const float* xn, float* y, int ne, int count, int low_rank, int tokens);
int rsycl_swiglu_split(rsycl_ctx*, const float* gu, float* h_out, int tokens, int inter);
int rsycl_moe_route_prefill(rsycl_ctx*, const float* logits, const float* x, const float* shared_gate_w, float* wts,
                            float* gl, uint32_t* exp_counts, uint32_t* exp_offsets, uint32_t* slot_exp,
                            uint32_t* slot_local, uint32_t* sorted_tok, uint32_t* sorted_slot, uint32_t* work_buf,
                            int n_expert, int n_used, int hidden, int tokens);
int rsycl_moe_dpas_gu_prefill(rsycl_ctx*, const float* x, const void* blobs, const uint32_t* work_buf,
                              const uint32_t* sorted_tok, const uint32_t* sorted_slot, void* h_bf16_out, int max_works,
                              int tokens, int H, int I, int g32, size_t expert_stride, size_t gu_codes_off,
                              size_t gu_scales_off);
int rsycl_moe_dpas_dn_prefill(rsycl_ctx*, const void* h_bf16_in, const void* blobs, const uint32_t* work_buf,
                              const uint32_t* sorted_slot, float* out_buf, int max_works, int H, int I, int g32,
                              size_t expert_stride, size_t dn_codes_off, size_t dn_scales_off);
int rsycl_qsa_attend_dense_prefill(rsycl_ctx*, const float* q, const float* kc, const float* vc, const float* gate,
                                   float* o, int n_head, int n_kv, int hd, int n, int dense_pos0);
int rsycl_qsa_scores_prefill(rsycl_ctx*, const float* q, const float* pooled, float* scores, int pos0, int idx_heads,
                             int ihd, int kpool, int nbmax, int n);
// Prefill over the selected cells (`rsycl_qsa_select`): the union of the KV blocks of each 8 tokens,
// then the same XMX attention as the dense one over that union.
int rsycl_qsa_union(rsycl_ctx*, const uint32_t* cells, const uint32_t* count, uint32_t* un, int pos0, int kpool,
                    int stride, int un_stride, int n);
int rsycl_qsa_attend_sparse_prefill(rsycl_ctx*, const float* q, const float* kc, const float* vc, const uint32_t* un,
                                    const float* gate, float* o, int n_head, int n_kv, int hd, int un_stride,
                                    int kpool, int n, int pos0);
int rsycl_dn_delta_norm_gate_prefill(rsycl_ctx*, const float* conv, const float* ba, const float* qkvz,
                                     const float* dt_bias, const float* a, const float* norm_w, float* ssm,
                                     float* normed, int n, int n_v, int n_k, int hd, int ch, int qk, int stride,
                                     float eps);


// NemoChonk's latent experts (mxfp4.cpp): out[i] = down[ids[i]] * relu^2(up[ids[i]] * x), MXFP4.
// out[p] = down[e_p] * relu^2(up[e_p] * x[t_p]) for the n pairs (e_p, t_p) in device memory.
int rsycl_mxfp4_experts(rsycl_ctx* c, const void* up, const void* down, int latent, int hidden, const uint32_t* pairs,
                        int n, int tokens, const float* x, float* out, void* scratch, float limit);
int rsycl_mxfp4_experts_esimd(rsycl_ctx* c, const void* up, const void* down, int latent, int hidden,
                              const uint32_t* pairs, int n, const float* x, float* out, void* scratch, float limit);
int rsycl_mxfp4_experts_grouped(rsycl_ctx* c, const void* up, const void* down, int latent, int hidden,
                                const uint32_t* groups, int n_groups, int n, int tokens, const float* x, float* out,
                                void* scratch, float limit);

// NemoChonk's GDP layer (gdp.cpp). All buffers are f32 device memory.
typedef struct {
    int groups, state, value, steps, kernel;
    float decay_min, rms_eps;
} rsycl_gdp_dims;
typedef struct {
    const float *q, *k, *v, *alpha, *beta, *gate, *conv, *dt, *a, *norm;
    float *conv_state, *ssm, *scratch, *out;
} rsycl_gdp_buffers;
int rsycl_gdp(rsycl_ctx* c, const rsycl_gdp_dims* dims, const rsycl_gdp_buffers* buf, int tokens);

// NemoChonk's sparse attention (mqa.cpp). All buffers but `ids` are f32 device memory.
int rsycl_indexer_scores(rsycl_ctx* c, const float* q, const float* w, const float* index, float* score, int heads,
                         int dim, int cells);
int rsycl_indexer_scores_kv(rsycl_ctx* c, const float* q, const float* w, const void* index, float* score, int heads,
                            int dim, int cells, int index_ty);
int rsycl_indexer_scores_kv_batch(rsycl_ctx* c, const float* q, const float* w, const void* index, float* score,
                                  int heads, int dim, int pos, int t, int index_ty);
int rsycl_mqa_attend(rsycl_ctx* c, const float* q, const float* keys, const float* values, const uint32_t* ids,
                     float* scratch, float* out, int heads, int dim, int n);
int rsycl_mqa_attend_kv(rsycl_ctx* c, const float* q, const void* keys, const void* values, const uint32_t* ids,
                        float* scratch, float* out, int heads, int dim, int n, int k_ty, int v_ty);
// Batched MQA attention for `t` tokens starting at `pos`:
// - if `ids == NULL`: dense causal, token `tok` attends to `0 .. (pos + tok + 1)` (stride `pos + t`)
// - if `ids != NULL`: sparse, token `tok` attends to `n` cells `ids[tok * n .. (tok + 1) * n]`
int rsycl_mqa_attend_prefill_kv(rsycl_ctx* c, const float* q, const void* keys, const void* values,
                                const uint32_t* ids, float* scratch, float* out, int heads, int dim, int pos, int t,
                                int n, int k_ty, int v_ty);
// Stores `rows` f32 vectors of `dim` into `dst` at row `pos` in KV type `ty` (0=F32, 1=F16, 2=Q8_0).
int rsycl_kv_store(rsycl_ctx* c, const float* src, void* dst, int pos, int rows, int dim, int ty);

// NemoChonk's elementwise steps (nemo.cpp), one token, f32 device memory.
int rsycl_nc_stream_init(rsycl_ctx* c, const float* x, float* streams, int n, int ns);
int rsycl_nc_stream_read(rsycl_ctx* c, const float* streams, const float* w, float* x, int n, int ns);
int rsycl_nc_stream_read_rms_norm(rsycl_ctx* c, const float* streams, const float* w, const float* norm, float* y,
                                  int tokens, int n, int ns, float eps);
int rsycl_nc_stream_write(rsycl_ctx* c, float* streams, const float* mix, const float* write, const float* u, int n,
                          int ns);
int rsycl_nc_relu_sqr(rsycl_ctx* c, float* x, int n, float limit);
int rsycl_nc_layer_norm(rsycl_ctx* c, const float* x, const float* w, const float* b, float* y, int n, int rows,
                        float eps);
int rsycl_nc_add(rsycl_ctx* c, const float* a, const float* b, float* y, int n);
int rsycl_nc_add_stream_write(rsycl_ctx* c, float* streams, const float* mix, const float* write, const float* a,
                              const float* b, int n, int ns);
int rsycl_nc_combine_experts(rsycl_ctx* c, const float* experts_out, const uint32_t* starts, const float* weights,
                             float* latent, int tokens, int dim);
int rsycl_nemo_steer_streams(rsycl_ctx* c, float* streams, const float* dir, float scale, int mode, int t, int e,
                             int ns);

#ifdef __cplusplus
}
#endif

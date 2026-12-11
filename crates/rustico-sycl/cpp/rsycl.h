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

rsycl_ctx* rsycl_ctx_new(int device);
void rsycl_ctx_free(rsycl_ctx*);

// Device (USM) memory. Return NULL on failure.
void* rsycl_alloc(rsycl_ctx*, size_t bytes);
void rsycl_free(rsycl_ctx*, void*);
int rsycl_upload(rsycl_ctx*, void* dst, const void* src, size_t bytes);
int rsycl_download(rsycl_ctx*, void* dst, const void* src, size_t bytes);
int rsycl_wait(rsycl_ctx*);

// y[t * rows + r] = sum_c W[r][c] * x[t * cols + c] for `tokens` rows of x. `type` is the
// rd::Type of cpp/dequant.h (0 f32, 1 f16, 2 bf16, 3 q8_0, 4 q4_k, 5 q5_k, 6 q6_k, 7 iq4_xs,
// 8 iq2_xxs, 9 iq2_xs, 10 iq2_s, 11 iq3_xxs, 12 iq3_s, 13 iq1_s, 14 iq1_m), W in the GGUF layout,
// `tables` the device copy of rustico_quant::iq_buffer (8480 words; may be NULL for non-IQ types).
// cols must be a multiple of the type's block values. Returns 0 on success.
int rsycl_matvec(rsycl_ctx*, int type, const void* w, const float* x, float* y, int rows, int cols,
                 int tokens, const uint32_t* tables);

#ifdef __cplusplus
}
#endif

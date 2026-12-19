#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
namespace ex = sycl::ext::oneapi::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
static float h2f(const uint8_t* p) { uint16_t u; memcpy(&u, p, 2); return (float)sycl::bit_cast<sycl::half>(u); }
static inline float dh(const uint8_t* p) { return h2f(p); }

constexpr int BB = 176, Q8B = 36;
// scales of sub-block s (get_scale_min_k4)
static inline void sm(const uint8_t* q, int j, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int SGS>
void run(sycl::queue& q, const uint8_t* W, const uint8_t* X, float* Y, int R, int C, int T) {
    const int nb = C / 256;
    const size_t xstride = (size_t)(C / 32) * Q8B, rb = (size_t)nb * BB;
    const int rows_per_wg = 16 * SGS;
    const size_t groups = (R + rows_per_wg - 1) / rows_per_wg;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> Bt(sycl::range<1>(SGS * 128), h);
        sycl::local_accessor<int8_t, 1> At(sycl::range<1>(SGS * 256), h);
        sycl::local_accessor<int32_t, 1> Ct(sycl::range<1>(SGS * 128), h);
        h.parallel_for(sycl::nd_range<1>(groups * 16 * SGS, 16 * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sgi = (int)sg.get_group_id()[0], n = (int)sg.get_local_id()[0];
            const size_t row0 = it.get_group(0) * rows_per_wg + sgi * 16;
            const size_t row = row0 + n;
            const bool live = row < (size_t)R;
            const uint8_t* wr = W + (live ? row : 0) * rb;
            uint32_t* bt = &Bt[sgi * 128];
            int8_t* at = &At[sgi * 256];
            int32_t* ct = &Ct[sgi * 128];
            float acc[8];
            for (int t = 0; t < 8; t++) acc[t] = 0.f;
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major> ma;
            mx::joint_matrix<sycl::sub_group, uint8_t, mx::use::b, 32, 16, mx::layout::ext_intel_packed> mb;
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, 16> mc;
            const int tl = n / 2, half = n % 2;  // A-tile loader: token, 16-byte half
            for (int kb = 0; kb < nb; kb++) {
                const uint8_t* b = wr + (size_t)kb * BB;
                const float d = dh(b), dmin = dh(b + 2);
                int scs[8], mns[8];
                for (int s = 0; s < 8; s++) sm(b + 4, s, scs[s], mns[s]);
                const uint8_t* qh = b + 16;
                const uint8_t* ql = b + 48;
                for (int s = 0; s < 8; s++) {
                    #pragma unroll
                    for (int w = 0; w < 8; w++) {
                        uint32_t lq, hq;
                        memcpy(&lq, ql + (s / 2) * 32 + 4 * w, 4);
                        memcpy(&hq, qh + 4 * w, 4);
                        const uint32_t lo = (s & 1) ? ((lq >> 4) & 0x0F0F0F0Fu) : (lq & 0x0F0F0F0Fu);
                        bt[w * 16 + n] = lo | (((hq >> s) & 0x01010101u) << 4);
                    }
                    // activations of tile (8 tokens x 32) and their exact sums
                    const int blk = kb * 8 + s;
                    int ssum = 0;
                    {
                        sycl::vec<int32_t, 4> v(0);
                        if (tl < T) {
                            const uint8_t* xp = X + (size_t)tl * xstride + (size_t)blk * Q8B + 4 + half * 16;
                            for (int i = 0; i < 4; i++) { int32_t w; memcpy(&w, xp + 4 * i, 4); v[i] = w; }
                        }
                        for (int i = 0; i < 4; i++) {
                            const int32_t w = v[i];
                            ssum += (int8_t)(w) + (int8_t)(w >> 8) + (int8_t)(w >> 16) + (int8_t)(w >> 24);
                            memcpy(at + tl * 32 + half * 16 + 4 * i, &w, 4);
                        }
                    }
                    ssum += sycl::permute_group_by_xor(sg, ssum, 1);
                    sycl::group_barrier(sg);
                    mx::joint_matrix_load(sg, ma, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(at), 32);
                    mx::joint_matrix_load(sg, mb, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<uint8_t*>(bt)), 64);
                    mx::joint_matrix_fill(sg, mc, 0);
                    mx::joint_matrix_mad(sg, mc, ma, mb, mc);
                    mx::joint_matrix_store(sg, mc, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(ct), 16, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    const float ds = d * (float)scs[s], dm = dmin * (float)mns[s];
                    for (int t = 0; t < 8; t++) {
                        if (t >= T) break;
                        const float d8 = h2f(X + (size_t)t * xstride + (size_t)blk * Q8B);
                        const int sm8 = sycl::select_from_group(sg, ssum, 2 * t);
                        acc[t] += d8 * (ds * (float)ct[t * 16 + n] - dm * (float)sm8);
                    }
                    sycl::group_barrier(sg);
                }
            }
            if (live) for (int t = 0; t < 8; t++) if (t < T) Y[(size_t)t * R + row] = acc[t];
        });
    });
}

int main(int argc, char** argv) {
    int R = 12288, C = 2048;
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::enable_profiling{}};
    printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const int nb = C / 256;
    std::mt19937 rng(1);
    std::vector<uint8_t> w((size_t)R * nb * BB);
    for (auto& b : w) b = rng();
    for (size_t i = 0; i < (size_t)R * nb; i++) { uint16_t d = 0x2800 + (rng() & 0xff), m = 0x2800 + (rng() & 0xff); memcpy(&w[i * BB], &d, 2); memcpy(&w[i * BB + 2], &m, 2); }
    const int TM = 8;
    std::vector<uint8_t> x((size_t)TM * (C / 32) * Q8B);
    for (int t = 0; t < TM; t++) for (int b = 0; b < C / 32; b++) {
        uint8_t* p = &x[((size_t)t * (C / 32) + b) * Q8B];
        float dd = 0.01f + 0.001f * (rng() % 10); sycl::half hd = dd; uint16_t u = sycl::bit_cast<uint16_t>(hd); memcpy(p, &u, 2);
        int sum = 0; for (int i = 0; i < 32; i++) { int8_t v = (int)(rng() % 255) - 127; p[4 + i] = (uint8_t)v; sum += v; }
        sycl::half hs = (float)hd * sum; u = sycl::bit_cast<uint16_t>(hs); memcpy(p + 2, &u, 2);
    }
    auto* dW = sycl::malloc_device<uint8_t>(w.size(), q); auto* dX = sycl::malloc_device<uint8_t>(x.size(), q);
    auto* dY = sycl::malloc_device<float>((size_t)R * TM, q);
    q.memcpy(dW, w.data(), w.size()); q.memcpy(dX, x.data(), x.size()); q.wait();
    // host reference (double)
    auto ref = [&](int t, int r) {
        double acc = 0;
        for (int kb = 0; kb < nb; kb++) {
            const uint8_t* b = &w[((size_t)r * nb + kb) * BB];
            float d = h2f(b), dmin = h2f(b + 2);
            for (int s = 0; s < 8; s++) {
                int sc, mn; sm(b + 4, s, sc, mn);
                const uint8_t* xb = &x[((size_t)t * (C / 32) + kb * 8 + s) * Q8B];
                float d8 = h2f(xb);
                long isum = 0, qs = 0;
                for (int l = 0; l < 32; l++) {
                    int lo = (s & 1) ? (b[48 + (s / 2) * 32 + l] >> 4) : (b[48 + (s / 2) * 32 + l] & 15);
                    int hi = (b[16 + l] >> s) & 1;
                    int qv = lo | (hi << 4);
                    int a = (int8_t)xb[4 + l];
                    isum += (long)qv * a; qs += a;
                }
                acc += (double)d8 * ((double)d * sc * isum - (double)dmin * mn * qs);
            }
        }
        return acc;
    };
    for (int T : {1, 2, 4, 8}) {
        for (int sgs : {1, 2, 4}) {
            run<1>(q, dW, dX, dY, R, C, T); q.wait();
            // time properly with a loop of 20 launches
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; i++) { if (sgs == 1) run<1>(q, dW, dX, dY, R, C, T); else if (sgs == 2) run<2>(q, dW, dX, dY, R, C, T); else run<4>(q, dW, dX, dY, R, C, T); }
            q.wait();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
            std::vector<float> y((size_t)R * TM); q.memcpy(y.data(), dY, y.size() * 4).wait();
            double maxrel = 0;
            for (int t = 0; t < T; t++) for (int r : {0, 1, 15, 16, 777, R - 1}) { double rf = ref(t, r); maxrel = std::max(maxrel, std::fabs(rf - y[(size_t)t * R + r]) / (std::fabs(rf) + 1e-6)); }
            printf("T=%d sgs=%d: %.1f us/call  (%.0f GB/s)  max rel err %.2e\n", T, sgs, us, (double)w.size() / us / 1e3, maxrel);
        }
    }
}

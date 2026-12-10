// Elementary f32 kernels: they also prove the build → load → launch pipeline.
#include "common.cuh"

extern "C" __global__ void fill_f32(float *x, float v, unsigned long long n) {
    RUSTICO_FOR_EACH(i, n) { x[i] = v; }
}

// y = a·x + y
extern "C" __global__ void axpy_f32(float *y, const float *x, float a, unsigned long long n) {
    RUSTICO_FOR_EACH(i, n) { y[i] = fmaf(a, x[i], y[i]); }
}


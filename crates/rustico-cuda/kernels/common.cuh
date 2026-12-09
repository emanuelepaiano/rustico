// Shared helpers for rustico's kernels.
#pragma once

// Grid-stride loop over `n` elements.
#define RUSTICO_FOR_EACH(i, n)                                                  \
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x +   \
                                threadIdx.x;                                     \
         i < (n); i += (unsigned long long)gridDim.x * blockDim.x)

#define RUSTICO_WARP 32

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = RUSTICO_WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = RUSTICO_WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result.
// `scratch` holds 32 floats of shared memory.
__device__ __forceinline__ float block_sum(float v, float *scratch) {
    const int lane = threadIdx.x % RUSTICO_WARP, warp = threadIdx.x / RUSTICO_WARP;
    v = warp_sum(v);
    __syncthreads();  // scratch may still be read by a previous reduction
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = lane < blockDim.x / RUSTICO_WARP ? scratch[lane] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v, float *scratch) {
    const int lane = threadIdx.x % RUSTICO_WARP, warp = threadIdx.x / RUSTICO_WARP;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = lane < blockDim.x / RUSTICO_WARP ? scratch[lane] : __int_as_float(0xff800000);
    return warp_max(v);
}

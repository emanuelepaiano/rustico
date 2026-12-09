// Shared helpers for rustico's kernels.
#pragma once

// Grid-stride loop over `n` elements.
#define RUSTICO_FOR_EACH(i, n)                                                  \
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x +   \
                                threadIdx.x;                                     \
         i < (n); i += (unsigned long long)gridDim.x * blockDim.x)

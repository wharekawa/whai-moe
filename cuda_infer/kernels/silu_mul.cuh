/*
 * silu_mul.cuh — fused SwiGLU half on CUDA.
 *
 *   out[i] = silu(gate[i]) * up[i]
 *   silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
 *
 * Element-wise; one thread per element. Uses __expf (fast intrinsic, slightly
 * less accurate than expf but well within our 1e-4 tolerance).
 *
 * blockDim.x = 256, gridDim.x = ceil(n / 256).
 */

#ifndef WHAI_CUDA_KERNEL_SILU_MUL_CUH
#define WHAI_CUDA_KERNEL_SILU_MUL_CUH

#include <cuda_runtime.h>

#define CUDA_SILU_BLOCK  256

/* Note: `out` is intentionally NOT __restrict__ — the SwiGLU intermediate
 * step legitimately aliases out with the `up` buffer (we overwrite up in
 * place to save a buffer). The kernel is element-wise so there's no race. */
extern "C" __global__
void silu_mul(const float * __restrict__ gate,
              const float *              up,
              float       *              out,
              int n)
{
    int i = blockIdx.x * CUDA_SILU_BLOCK + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float silu = g / (1.0f + __expf(-g));
    out[i] = silu * up[i];
}

#endif /* WHAI_CUDA_KERNEL_SILU_MUL_CUH */

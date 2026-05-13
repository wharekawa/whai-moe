/*
 * moe_matmul.cuh — float32 matrix-vector multiply with shared-memory tiling.
 *
 *   y[i] = Σ_k  W[i, k] * x[k]      for i in [0, out_dim)
 *
 * CUDA port of shaders/moe_matmul.comp with these widened parameters:
 *   - blockDim.x = 128  (CUDA warp×4 — wider than Vulkan's 64)
 *   - shared tile  = 512 floats  (2× the GLSL tile — Blackwell L1 is large)
 *   - gridDim.x  = ceil(out_dim / 128)
 *   - Each block handles 128 contiguous output rows.
 *   - 128 threads × 4 floats per chunk = 512 tile loads per iteration.
 *   - Uses __fma_rn for FMA precision (round-to-nearest, no flush-to-zero).
 *
 * Hot kernel: called 3× per expert (gate/up/down) + 1× for the LM head.
 * Numerically within 1e-4 of the Vulkan moe_matmul (same algorithm, wider tile).
 */

#ifndef WHAI_CUDA_KERNEL_MOE_MATMUL_CUH
#define WHAI_CUDA_KERNEL_MOE_MATMUL_CUH

#include <cuda_runtime.h>

#define CUDA_MATMUL_BLOCK     128
#define CUDA_MATMUL_TILE      512

extern "C" __global__
void moe_matmul(const float * __restrict__ W,
                const float * __restrict__ x,
                float       * __restrict__ y,
                int out_dim, int in_dim)
{
    __shared__ float tile[CUDA_MATMUL_TILE];

    int tid = threadIdx.x;
    int row = blockIdx.x * CUDA_MATMUL_BLOCK + tid;

    float acc = 0.0f;

    /* Iterate the input vector in CUDA_MATMUL_TILE-element chunks. */
    for (int chunk_start = 0; chunk_start < in_dim; chunk_start += CUDA_MATMUL_TILE) {

        /* ── Cooperative tile load (all 128 threads participate) ──
         * 128 threads × 4 elements = 512 floats per tile. */
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int idx = chunk_start + tid * 4 + k;
            tile[tid * 4 + k] = (idx < in_dim) ? x[idx] : 0.0f;
        }
        __syncthreads();

        /* ── Per-row dot product over this tile ── */
        if (row < out_dim) {
            int remaining = in_dim - chunk_start;
            int end       = remaining < CUDA_MATMUL_TILE ? remaining : CUDA_MATMUL_TILE;
            for (int k = 0; k < end; k++) {
                /* __fma_rn: IEEE round-to-nearest FMA, no precision loss */
                acc = __fma_rn(W[row * in_dim + chunk_start + k], tile[k], acc);
            }
        }
        __syncthreads();
    }

    if (row < out_dim) y[row] = acc;
}

#endif /* WHAI_CUDA_KERNEL_MOE_MATMUL_CUH */

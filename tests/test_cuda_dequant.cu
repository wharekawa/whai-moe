/*
 * test_cuda_dequant.cu — exercises kernels/dequant_q4.cuh on the RTX 5050.
 *
 * Same fixture as test_dequant_gpu.c (Vulkan):
 *   W = 8 × uint32 = 0x76543210  (nibbles 0..7 low to high)
 *   S = BF16 0.5 in low 16 = 0x3F00
 *   B = BF16 -1.0 in low 16 = 0xBF80
 *
 * Expected output (8 repetitions of nibble * 0.5 + (-1.0)):
 *   [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5] × 8 = 64 floats
 *
 * Bit-identical to cpu_dequant_q4_row tolerance: 1e-4.
 */

#include "test_cuda_common.h"
#include "../cuda_infer/kernels/dequant_q4.cuh"

#include <stdint.h>
#include <string.h>

int main(void) {
    int rc = cuda_test_init_or_skip();
    if (rc != 0) return rc;

    fprintf(stderr, "── test_cuda_dequant ──\n");

    const int N_GROUPS = 1;
    const int N_ELEMS  = N_GROUPS * 64;

    uint32_t h_W[8];   for (int i = 0; i < 8; i++) h_W[i] = 0x76543210u;
    uint32_t h_S[1] = { 0x3F00u };
    uint32_t h_B[1] = { 0xBF80u };

    uint32_t *d_W, *d_S, *d_B;
    float    *d_out;
    CUDA_CHECK(cudaMalloc((void **)&d_W, sizeof(h_W)));
    CUDA_CHECK(cudaMalloc((void **)&d_S, sizeof(h_S)));
    CUDA_CHECK(cudaMalloc((void **)&d_B, sizeof(h_B)));
    CUDA_CHECK(cudaMalloc((void **)&d_out, (size_t)N_ELEMS * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_W, h_W, sizeof(h_W), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, sizeof(h_S), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, sizeof(h_B), cudaMemcpyHostToDevice));

    /* blockDim.x = 64, gridDim.x = n_groups (per kernel spec) */
    dequant_q4<<<N_GROUPS, CUDA_DEQUANT_GROUP_SIZE>>>(
        d_W, d_S, d_B, d_out, N_GROUPS, /*w*/0, /*s*/0, /*b*/0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_out[64];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));

    float expect[8] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f };
    char name[32];
    for (int i = 0; i < N_ELEMS; i++) {
        snprintf(name, sizeof(name), "out[%d]", i);
        check_near(h_out[i], expect[i & 7], 1e-4f, name);
    }

    cudaFree(d_W); cudaFree(d_S); cudaFree(d_B); cudaFree(d_out);
    return cuda_test_finish();
}

/*
 * test_cuda_matmul.cu — exercises kernels/moe_matmul.cuh on the RTX 5050.
 *
 * Same 3 cases as test_moe_matmul_gpu.c (Vulkan):
 *   T1: hand-calc 4×2 — weight=[1,0,0,0; 1,1,1,1], x=[1,2,3,4]  → [1, 10]
 *   T2: identity 64×4096 (1 tile chunk batch)                     → out[i] = x[i]
 *   T3: identity 128×128 (2 workgroups)                            → out[i] = 2·i
 *
 * Tolerance 1e-4 (vs Vulkan moe_matmul, per kernel spec).
 */

#include "test_cuda_common.h"
#include "../cuda_infer/kernels/moe_matmul.cuh"

#include <stdint.h>
#include <string.h>

static int run_matmul(const float *h_W, int in_dim,
                      const float *h_x, int out_dim,
                      float *h_out) {
    size_t w_b = (size_t)out_dim * in_dim * sizeof(float);
    size_t x_b = (size_t)in_dim * sizeof(float);
    size_t y_b = (size_t)out_dim * sizeof(float);

    float *d_W, *d_x, *d_y;
    CUDA_CHECK(cudaMalloc((void **)&d_W, w_b));
    CUDA_CHECK(cudaMalloc((void **)&d_x, x_b));
    CUDA_CHECK(cudaMalloc((void **)&d_y, y_b));

    CUDA_CHECK(cudaMemcpy(d_W, h_W, w_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0, y_b));

    int gx = (out_dim + CUDA_MATMUL_BLOCK - 1) / CUDA_MATMUL_BLOCK;
    moe_matmul<<<gx, CUDA_MATMUL_BLOCK>>>(d_W, d_x, d_y, out_dim, in_dim);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_y, y_b, cudaMemcpyDeviceToHost));
    cudaFree(d_W); cudaFree(d_x); cudaFree(d_y);
    return 0;
}

int main(void) {
    int rc = cuda_test_init_or_skip();
    if (rc != 0) return rc;

    fprintf(stderr, "── test_cuda_matmul ──\n");

    /* ─── T1: hand-calc 4×2 ─── */
    fprintf(stderr, "── T1 hand-calc 4×2 ──\n");
    {
        float w[2 * 4] = { 1, 0, 0, 0,  1, 1, 1, 1 };
        float x[4]     = { 1, 2, 3, 4 };
        float y[2]     = { 0 };
        if (run_matmul(w, 4, x, 2, y) != 0) { g_failed++; goto t2; }
        check_near(y[0],  1.0f, 1e-4f, "T1 out[0]=1");
        check_near(y[1], 10.0f, 1e-4f, "T1 out[1]=10");
    }

    /* ─── T2: identity-like 64×4096 ─── */
t2:
    fprintf(stderr, "── T2 identity-like 64×4096 ──\n");
    {
        const int IN = 4096, OUT = 64;
        float *w = (float *)calloc((size_t)OUT * IN, sizeof(float));
        float *x = (float *)calloc((size_t)IN, sizeof(float));
        float *y = (float *)calloc((size_t)OUT, sizeof(float));
        for (int i = 0; i < OUT; i++) w[i * IN + i] = 1.0f;
        for (int i = 0; i < OUT; i++) x[i] = (float)i;
        if (run_matmul(w, IN, x, OUT, y) != 0) { g_failed++; goto t3; }
        char name[32];
        for (int i = 0; i < OUT; i++) {
            snprintf(name, sizeof(name), "T2 out[%d]", i);
            check_near(y[i], (float)i, 1e-4f, name);
        }
        free(w); free(x); free(y);
    }

    /* ─── T3: identity 128×128 (2 workgroups @ blockDim=128) ─── */
t3:
    fprintf(stderr, "── T3 identity 128×128 ──\n");
    {
        const int IN = 128, OUT = 128;
        float *w = (float *)calloc((size_t)OUT * IN, sizeof(float));
        float *x = (float *)calloc((size_t)IN, sizeof(float));
        float *y = (float *)calloc((size_t)OUT, sizeof(float));
        for (int i = 0; i < OUT; i++) w[i * IN + i] = 1.0f;
        for (int i = 0; i < IN;  i++) x[i] = (float)(i * 2);
        if (run_matmul(w, IN, x, OUT, y) != 0) { g_failed++; goto done; }
        char name[32];
        for (int i = 0; i < OUT; i++) {
            snprintf(name, sizeof(name), "T3 out[%d]", i);
            check_near(y[i], (float)(i * 2), 1e-4f, name);
        }
        free(w); free(x); free(y);
    }

done:
    return cuda_test_finish();
}

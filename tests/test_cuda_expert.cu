/*
 * test_cuda_expert.cu — full SSD→dequant→matmul×2→silu_mul→matmul on RTX 5050.
 *
 * Same fixture as test_expert_gpu.c (Vulkan):
 *   All-zero packed expert (weights=0, scales=BF16 1.0, biases=BF16 0.0)
 *   → every dequantised weight = 0 → every matmul output = 0
 *   → silu(0)*0 = 0 → final hidden_out = [0]×4096
 *
 * Reports: GPU name, VRAM before/after, kernel execution time per expert.
 */

#include "test_cuda_common.h"
#include "../cuda_infer/cuda_ctx.h"
#include "../cuda_infer/kernels/expert_fwd.cuh"
#include "../vulkan_infer/whai_config.h"

#include <stdint.h>
#include <string.h>

/* Fill one sub-section (gate/up/down) of the packed expert with zeros + BF16 1.0 scales */
static void fill_zero_section(uint8_t *base,
                              size_t w_off, size_t w_bytes,
                              size_t s_off, size_t s_bytes,
                              size_t b_off, size_t b_bytes) {
    memset(base + w_off, 0, w_bytes);
    uint16_t *S = (uint16_t *)(base + s_off);
    for (size_t i = 0; i < s_bytes / 2; i++) S[i] = 0x3F80u;   /* BF16 1.0 */
    memset(base + b_off, 0, b_bytes);                            /* BF16 0.0 */
}

int main(void) {
    int rc = cuda_test_init_or_skip();
    if (rc != 0) return rc;

    fprintf(stderr, "── test_cuda_expert ──\n");

    CUDACtx ctx;
    if (cuda_ctx_init(&ctx) != 0) {
        fprintf(stderr, "FAIL: cuda_ctx_init\n");
        return 1;
    }

    /* ── Build host-side all-zero synthetic expert (7 MB) ── */
    uint8_t *h_expert = (uint8_t *)calloc(1, EXPERT_SIZE);
    fill_zero_section(h_expert, GATE_W_OFF, 2097152, GATE_S_OFF, 131072, GATE_B_OFF, 131072);
    fill_zero_section(h_expert, UP_W_OFF,   2097152, UP_S_OFF,   131072, UP_B_OFF,   131072);
    fill_zero_section(h_expert, DOWN_W_OFF, 2097152, DOWN_S_OFF, 131072, DOWN_B_OFF, 131072);

    /* ── Allocate device buffers for the expert + input + output ── */
    uint32_t *d_expert = nullptr;
    float    *d_in     = nullptr;
    float    *d_out    = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_expert, EXPERT_SIZE));
    CUDA_CHECK(cudaMalloc((void **)&d_in,  HIDDEN_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_out, HIDDEN_DIM * sizeof(float)));

    /* ── Upload expert + input via async transfer stream (the production path) ── */
    CUDA_CHECK(cudaMemcpyAsync(d_expert, h_expert, EXPERT_SIZE,
                               cudaMemcpyHostToDevice, ctx.transfer_stream));

    /* hidden_in: arbitrary non-zero vector */
    float h_in[HIDDEN_DIM];
    for (int i = 0; i < HIDDEN_DIM; i++) h_in[i] = 1.0f + 0.001f * (float)i;
    CUDA_CHECK(cudaMemcpyAsync(d_in, h_in, HIDDEN_DIM * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.transfer_stream));

    /* Wait for transfer to finish before kicking off compute */
    CUDA_CHECK(cudaStreamSynchronize(ctx.transfer_stream));

    /* ── Time the 7-kernel sequence with CUDA events ── */
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start, ctx.compute_stream));
    int frc = cuda_fused_expert_forward(&ctx, d_expert, d_in, d_out, ctx.compute_stream);
    CUDA_CHECK(cudaEventRecord(ev_stop, ctx.compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    fprintf(stderr, "cuda_fused_expert_forward: %.2f ms  (7 kernels on compute_stream)\n", ms);

    if (frc != 0) g_failed++;

    /* ── Verify hidden_out is all zeros, no NaN ── */
    float h_out[HIDDEN_DIM];
    CUDA_CHECK(cudaMemcpy(h_out, d_out, HIDDEN_DIM * sizeof(float), cudaMemcpyDeviceToHost));

    int n_zero = 0, n_nan = 0;
    float max_abs = 0.0f;
    for (int i = 0; i < HIDDEN_DIM; i++) {
        if (isnan(h_out[i])) n_nan++;
        else {
            float a = fabsf(h_out[i]);
            if (a > max_abs) max_abs = a;
            if (a < 1e-4f) n_zero++;
        }
    }
    fprintf(stderr, "n_zero=%d/%d  n_nan=%d  max|out|=%.2e\n",
            n_zero, HIDDEN_DIM, n_nan, max_abs);

    if (n_nan == 0)           g_passed++; else { g_failed++; fprintf(stderr, "FAIL: NaN in output\n"); }
    if (n_zero == HIDDEN_DIM) g_passed++; else { g_failed++; fprintf(stderr, "FAIL: not all zero\n"); }
    if (max_abs < 1e-4f)      g_passed++; else { g_failed++; fprintf(stderr, "FAIL: max|out| > 1e-4\n"); }

    /* ── VRAM diagnostic ── */
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "VRAM after: %.2f GB free / %.2f GB total (used %.0f MB)\n",
            (double)free_b / 1e9, (double)total_b / 1e9,
            (double)(total_b - free_b) / 1e6);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_out);
    cudaFree(d_in);
    cudaFree(d_expert);
    free(h_expert);
    cuda_ctx_destroy(&ctx);

    return cuda_test_finish();
}

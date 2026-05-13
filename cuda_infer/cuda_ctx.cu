/*
 * cuda_ctx.cu — CUDA device init, dual-stream + pre-allocated buffer setup.
 */

#include "cuda_ctx.h"

#include <stdio.h>
#include <string.h>

#define CUDA_CHECK(call) do {                                              \
    cudaError_t _e = (call);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %d at %s:%d (%s): %s\n",               \
                _e, __FILE__, __LINE__, #call, cudaGetErrorString(_e));    \
        return -1;                                                         \
    }                                                                      \
} while (0)

extern "C" int cuda_ctx_init(CUDACtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "[cuda] no CUDA devices visible\n");
        return -1;
    }

    /* Pick device 0 (RTX 5050 in this machine; multi-GPU support comes later) */
    ctx->device_id = 0;
    CUDA_CHECK(cudaSetDevice(ctx->device_id));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx->device_id));
    strncpy(ctx->device_name, prop.name, sizeof(ctx->device_name) - 1);
    fprintf(stderr, "[cuda] device 0: %s (sm_%d%d, %.1f GB total)\n",
            prop.name, prop.major, prop.minor,
            (double)prop.totalGlobalMem / 1e9);
    ctx->total_vram_bytes = prop.totalGlobalMem;

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    ctx->free_vram_bytes_at_init = free_b;
    fprintf(stderr, "[cuda] free VRAM at init: %.2f GB / %.2f GB\n",
            (double)free_b / 1e9, (double)total_b / 1e9);

    /* Streams: compute (kernels) + transfer (cudaMemcpyAsync H2D).
     * Non-blocking flag lets them run concurrently with the default stream
     * and with each other on Blackwell SM partitioning. */
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->compute_stream,  cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->transfer_stream, cudaStreamNonBlocking));

    /* ──── Pinned host staging (faster H2D transfers — see Programming Guide §3.2.6) ──── */
    CUDA_CHECK(cudaMallocHost((void **)&ctx->h_staging, CUDA_STAGING_BYTES));

    /* ──── Device-side staging (ping-pong A/B sets of MAX_K slots each) ──── */
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_staging, CUDA_STAGING_BYTES));

    /* ──── Per-expert dequant scratch (float32) ──── */
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_gate_dequant, CUDA_GATE_DEQUANT_BYTES));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_up_dequant,   CUDA_UP_DEQUANT_BYTES));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_down_dequant, CUDA_DOWN_DEQUANT_BYTES));

    /* ──── Per-expert activations ──── */
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_scratch_gate,
                          (size_t)CUDA_GATE_OUT_FLOATS * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_scratch_up,
                          (size_t)CUDA_UP_OUT_FLOATS   * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&ctx->d_scratch_down,
                          (size_t)CUDA_DOWN_OUT_FLOATS * sizeof(float)));

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_b);
    fprintf(stderr,
        "[cuda] allocations: %zu MB staging × 2 (host pinned + device) "
        "+ 3 × 16 MB dequant + activations = ~%.0f MB device\n",
        CUDA_STAGING_BYTES / (1024 * 1024),
        (double)(free_b - free_after) / (1024.0 * 1024.0));

    fprintf(stderr, "[cuda] streams: compute=%p transfer=%p (non-blocking)\n",
            (void *)ctx->compute_stream, (void *)ctx->transfer_stream);
    fprintf(stderr, "[cuda] init complete\n");
    return 0;
}

extern "C" void cuda_ctx_destroy(CUDACtx *ctx) {
    if (!ctx) return;
    /* Wait for everything in flight before freeing */
    if (ctx->compute_stream)  cudaStreamSynchronize(ctx->compute_stream);
    if (ctx->transfer_stream) cudaStreamSynchronize(ctx->transfer_stream);

    if (ctx->d_scratch_down)  cudaFree(ctx->d_scratch_down);
    if (ctx->d_scratch_up)    cudaFree(ctx->d_scratch_up);
    if (ctx->d_scratch_gate)  cudaFree(ctx->d_scratch_gate);
    if (ctx->d_down_dequant)  cudaFree(ctx->d_down_dequant);
    if (ctx->d_up_dequant)    cudaFree(ctx->d_up_dequant);
    if (ctx->d_gate_dequant)  cudaFree(ctx->d_gate_dequant);
    if (ctx->d_staging)       cudaFree(ctx->d_staging);
    if (ctx->h_staging)       cudaFreeHost(ctx->h_staging);

    if (ctx->transfer_stream) cudaStreamDestroy(ctx->transfer_stream);
    if (ctx->compute_stream)  cudaStreamDestroy(ctx->compute_stream);

    memset(ctx, 0, sizeof(*ctx));
}

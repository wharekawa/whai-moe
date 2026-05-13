/*
 * cuda_ctx.h — CUDA device init, stream management, pre-allocated buffers.
 *
 * Dual-stream architecture (the Blackwell async-overlap win):
 *
 *   compute_stream  : runs all GPU kernels (dequant, matmul, silu_mul)
 *   transfer_stream : runs cudaMemcpyAsync H2D for expert weights
 *
 * On compute capability 12.0 these two streams execute concurrently via
 * SM partitioning. Per layer:
 *
 *   transfer_stream:  pread → h_staging → cudaMemcpyAsync → d_staging  (next layer)
 *                                ↓ (parallel)
 *   compute_stream:   dequant → matmul × 2 → silu_mul → matmul       (current layer)
 *
 * All device buffers are pre-allocated at session init and reused for the
 * lifetime of the process — same discipline as the Vulkan staging pool.
 */

#ifndef WHAI_CUDA_CTX_H
#define WHAI_CUDA_CTX_H

#include <cuda_runtime.h>
#include <stdint.h>
#include "../vulkan_infer/whai_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sizing constants — mirror Vulkan staging pool */
#define CUDA_K                       MAX_K       /* 8 expert slots */
#define CUDA_SLOTS_PER_SET           CUDA_K
#define CUDA_NUM_SETS                2           /* active + staging (double-buffer) */
#define CUDA_STAGING_BYTES           ((size_t)CUDA_SLOTS_PER_SET * CUDA_NUM_SETS * EXPERT_SIZE)

/* Per-expert dequantised-weight scratch sizes (float32) */
#define CUDA_GATE_DEQUANT_BYTES      ((size_t)MOE_INTERMEDIATE * HIDDEN_DIM * sizeof(float))   /* 16 MB */
#define CUDA_UP_DEQUANT_BYTES        ((size_t)MOE_INTERMEDIATE * HIDDEN_DIM * sizeof(float))   /* 16 MB */
#define CUDA_DOWN_DEQUANT_BYTES      ((size_t)HIDDEN_DIM * MOE_INTERMEDIATE * sizeof(float))   /* 16 MB */

/* Per-expert activation scratch */
#define CUDA_GATE_OUT_FLOATS         MOE_INTERMEDIATE
#define CUDA_UP_OUT_FLOATS           MOE_INTERMEDIATE
#define CUDA_DOWN_OUT_FLOATS         HIDDEN_DIM

typedef struct {
    int           device_id;
    cudaStream_t  compute_stream;
    cudaStream_t  transfer_stream;

    /* Staging: device-side ping-pong for expert weights */
    uint8_t      *d_staging;          /* 2 × K slots × 7 MB on the device */

    /* Pinned host staging — pread() target, then async H2D */
    uint8_t      *h_staging;          /* same size as d_staging */

    /* Per-expert dequant scratch (float32 dequantised weights) */
    float        *d_gate_dequant;     /* 16 MB */
    float        *d_up_dequant;       /* 16 MB */
    float        *d_down_dequant;     /* 16 MB */

    /* Per-expert activations between matmuls */
    float        *d_scratch_gate;     /* MOE_INTERMEDIATE = 1024 floats */
    float        *d_scratch_up;       /* 1024 floats */
    float        *d_scratch_down;     /* HIDDEN_DIM = 4096 floats (final expert output) */

    /* Diagnostic */
    char          device_name[256];
    size_t        total_vram_bytes;
    size_t        free_vram_bytes_at_init;
} CUDACtx;

/* Lifecycle */
int  cuda_ctx_init   (CUDACtx *ctx);
void cuda_ctx_destroy(CUDACtx *ctx);

/* Convenience: return the device-side staging slot pointer for set `set_idx`
 * (0=A, 1=B) and slot `k` within that set. */
static inline uint8_t *cuda_staging_slot(const CUDACtx *ctx, int set_idx, int k) {
    return ctx->d_staging + ((size_t)set_idx * CUDA_SLOTS_PER_SET + (size_t)k) * EXPERT_SIZE;
}
static inline uint8_t *cuda_staging_host_slot(const CUDACtx *ctx, int set_idx, int k) {
    return ctx->h_staging + ((size_t)set_idx * CUDA_SLOTS_PER_SET + (size_t)k) * EXPERT_SIZE;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* WHAI_CUDA_CTX_H */

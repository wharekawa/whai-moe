/*
 * expert_fwd.cuh — fused MoE expert forward pass on CUDA.
 *
 * Same 7-dispatch sequence as the Vulkan fused_expert_forward, all enqueued
 * on the compute stream so the kernels chain back-to-back without CPU
 * intervention. The transfer stream (cudaMemcpyAsync H2D for the NEXT
 * expert's packed weights) runs concurrently — that's the Blackwell async
 * overlap win.
 *
 *   1. dequant gate_proj   (W,S,B  →  d_gate_dequant)
 *   2. dequant up_proj     (W,S,B  →  d_up_dequant)
 *   3. dequant down_proj   (W,S,B  →  d_down_dequant)
 *   4. moe_matmul          (gate · hidden  →  d_scratch_gate)
 *   5. moe_matmul          (up   · hidden  →  d_scratch_up)
 *   6. silu_mul            (gate, up       →  d_scratch_up overwrite as "inter")
 *   7. moe_matmul          (down · inter   →  hidden_out)
 *
 * No fence/sync between dispatches — they're enqueued on the same stream,
 * so CUDA's implicit per-stream ordering serialises them on the GPU.
 */

#ifndef WHAI_CUDA_KERNEL_EXPERT_FWD_CUH
#define WHAI_CUDA_KERNEL_EXPERT_FWD_CUH

#include "../cuda_ctx.h"
#include "dequant_q4.cuh"
#include "moe_matmul.cuh"
#include "silu_mul.cuh"
#include "../../vulkan_infer/whai_config.h"

#include <stdint.h>

/* Expert sub-region constants in uint32 words within a packed expert buffer
 * (whai_config.h offsets are in BYTES; divide by 4). */
#define CUDA_GATE_W_U32   (GATE_W_OFF / 4u)
#define CUDA_GATE_S_U32   (GATE_S_OFF / 4u)
#define CUDA_GATE_B_U32   (GATE_B_OFF / 4u)
#define CUDA_UP_W_U32     (UP_W_OFF   / 4u)
#define CUDA_UP_S_U32     (UP_S_OFF   / 4u)
#define CUDA_UP_B_U32     (UP_B_OFF   / 4u)
#define CUDA_DOWN_W_U32   (DOWN_W_OFF / 4u)
#define CUDA_DOWN_S_U32   (DOWN_S_OFF / 4u)
#define CUDA_DOWN_B_U32   (DOWN_B_OFF / 4u)

/* Number of dequant groups per sub-region.
 *   gate/up: weight is [1024 × 4096] → 1024 rows × 64 groups = 65536 groups
 *   down   : weight is [4096 × 1024] → 4096 rows × 16 groups = 65536 groups */
#define CUDA_GATE_NUM_GROUPS  ((uint32_t)MOE_INTERMEDIATE * (uint32_t)(HIDDEN_DIM / GROUP_SIZE))
#define CUDA_DOWN_NUM_GROUPS  ((uint32_t)HIDDEN_DIM * (uint32_t)(MOE_INTERMEDIATE / GROUP_SIZE))

/* Launch helper — enqueues all 7 kernels on `stream`. Returns 0 on success.
 *
 *   d_expert_packed : 7 MB packed expert buffer on the device
 *   d_hidden_in     : float32[HIDDEN_DIM] input
 *   d_hidden_out    : float32[HIDDEN_DIM] output                     */
static inline int cuda_fused_expert_forward(
    CUDACtx       *ctx,
    const uint32_t *d_expert_packed,
    const float    *d_hidden_in,
    float          *d_hidden_out,
    cudaStream_t    stream)
{
    /* ─── 1) Dequant gate_proj ─── */
    dequant_q4<<<CUDA_GATE_NUM_GROUPS, CUDA_DEQUANT_GROUP_SIZE, 0, stream>>>(
        d_expert_packed, d_expert_packed, d_expert_packed,
        ctx->d_gate_dequant,
        (int)CUDA_GATE_NUM_GROUPS,
        (int)CUDA_GATE_W_U32, (int)CUDA_GATE_S_U32, (int)CUDA_GATE_B_U32);

    /* ─── 2) Dequant up_proj ─── */
    dequant_q4<<<CUDA_GATE_NUM_GROUPS, CUDA_DEQUANT_GROUP_SIZE, 0, stream>>>(
        d_expert_packed, d_expert_packed, d_expert_packed,
        ctx->d_up_dequant,
        (int)CUDA_GATE_NUM_GROUPS,
        (int)CUDA_UP_W_U32, (int)CUDA_UP_S_U32, (int)CUDA_UP_B_U32);

    /* ─── 3) Dequant down_proj ─── */
    dequant_q4<<<CUDA_DOWN_NUM_GROUPS, CUDA_DEQUANT_GROUP_SIZE, 0, stream>>>(
        d_expert_packed, d_expert_packed, d_expert_packed,
        ctx->d_down_dequant,
        (int)CUDA_DOWN_NUM_GROUPS,
        (int)CUDA_DOWN_W_U32, (int)CUDA_DOWN_S_U32, (int)CUDA_DOWN_B_U32);

    /* ─── 4) gate = W_gate · hidden ─── */
    int gx_gate = (MOE_INTERMEDIATE + CUDA_MATMUL_BLOCK - 1) / CUDA_MATMUL_BLOCK;
    moe_matmul<<<gx_gate, CUDA_MATMUL_BLOCK, 0, stream>>>(
        ctx->d_gate_dequant, d_hidden_in, ctx->d_scratch_gate,
        MOE_INTERMEDIATE, HIDDEN_DIM);

    /* ─── 5) up = W_up · hidden ─── */
    moe_matmul<<<gx_gate, CUDA_MATMUL_BLOCK, 0, stream>>>(
        ctx->d_up_dequant, d_hidden_in, ctx->d_scratch_up,
        MOE_INTERMEDIATE, HIDDEN_DIM);

    /* ─── 6) intermediate = silu(gate) * up
     * We overwrite d_scratch_up in place as the SwiGLU intermediate
     * (it's no longer needed; saves a buffer).                        */
    int gx_silu = (MOE_INTERMEDIATE + CUDA_SILU_BLOCK - 1) / CUDA_SILU_BLOCK;
    silu_mul<<<gx_silu, CUDA_SILU_BLOCK, 0, stream>>>(
        ctx->d_scratch_gate, ctx->d_scratch_up, ctx->d_scratch_up,
        MOE_INTERMEDIATE);

    /* ─── 7) hidden_out = W_down · intermediate ─── */
    int gx_down = (HIDDEN_DIM + CUDA_MATMUL_BLOCK - 1) / CUDA_MATMUL_BLOCK;
    moe_matmul<<<gx_down, CUDA_MATMUL_BLOCK, 0, stream>>>(
        ctx->d_down_dequant, ctx->d_scratch_up, d_hidden_out,
        HIDDEN_DIM, MOE_INTERMEDIATE);

    return 0;
}

#endif /* WHAI_CUDA_KERNEL_EXPERT_FWD_CUH */

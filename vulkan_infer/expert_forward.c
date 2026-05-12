/*
 * expert_forward.c — fused MoE expert MLP forward pass on Vulkan.
 *
 * The 7-dispatch sequence runs synchronously (each dispatch fence-waits
 * before the next). Real inference will move to async submit + pipeline
 * barriers, but for v0.1 correctness sync is enough.
 */

#define _GNU_SOURCE
#include "expert_forward.h"
#include "whai_config.h"

#include <stdio.h>
#include <string.h>

/* ============================================================================
 * Dimensional constants for one Qwen3.5 expert
 * ============================================================================ */

/* gate_proj / up_proj: hidden(4096) → moe_intermediate(1024)
 *   weight shape: [1024, 4096] float32  → 16 MB                       */
#define GATE_OUT_DIM    MOE_INTERMEDIATE                 /* 1024 */
#define GATE_IN_DIM     HIDDEN_DIM                       /* 4096 */
#define GATE_NUM_ELEMS  (GATE_OUT_DIM * GATE_IN_DIM)     /* 4,194,304 */
#define GATE_BYTES      (GATE_NUM_ELEMS * sizeof(float)) /* 16 MB */
#define GATE_NUM_GROUPS (GATE_OUT_DIM * (GATE_IN_DIM / GROUP_SIZE))  /* 1024*64 = 65536 */

/* down_proj: moe_intermediate(1024) → hidden(4096)
 *   weight shape: [4096, 1024] float32  → 16 MB                       */
#define DOWN_OUT_DIM    HIDDEN_DIM                       /* 4096 */
#define DOWN_IN_DIM     MOE_INTERMEDIATE                 /* 1024 */
#define DOWN_NUM_ELEMS  (DOWN_OUT_DIM * DOWN_IN_DIM)     /* 4,194,304 */
#define DOWN_BYTES      (DOWN_NUM_ELEMS * sizeof(float))
#define DOWN_NUM_GROUPS (DOWN_OUT_DIM * (DOWN_IN_DIM / GROUP_SIZE))  /* 4096*16 = 65536 */

/* All quant-bin offsets are in BYTES (whai_config.h); convert to uint32 words
 * before passing as push constants. */
#define U32_OFF(byte_off)  ((uint32_t)((byte_off) / 4))

/* ============================================================================
 * ExpertScratch lifecycle
 * ============================================================================ */

static int alloc_device(VulkanCtx *vk, size_t sz, VkBuffer *b, VkDeviceMemory *m) {
    return vk_alloc_buffer(vk, sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT   |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        b, m, NULL);
}

int expert_scratch_init(VulkanCtx *vk, ExpertScratch *s) {
    memset(s, 0, sizeof(*s));
    if (alloc_device(vk, GATE_BYTES,                   &s->w_gate, &s->w_gate_mem) != 0) return -1;
    if (alloc_device(vk, GATE_BYTES,                   &s->w_up,   &s->w_up_mem)   != 0) return -1;
    if (alloc_device(vk, DOWN_BYTES,                   &s->w_down, &s->w_down_mem) != 0) return -1;
    if (alloc_device(vk, GATE_OUT_DIM * sizeof(float), &s->gate_out, &s->gate_mem) != 0) return -1;
    if (alloc_device(vk, GATE_OUT_DIM * sizeof(float), &s->up_out,   &s->up_mem)   != 0) return -1;
    if (alloc_device(vk, GATE_OUT_DIM * sizeof(float), &s->intermediate, &s->inter_mem) != 0) return -1;

    fprintf(stderr,
        "[expert_scratch] allocated 3×%.1f MB dequant weights + 3×%zu B activations\n",
        (double)GATE_BYTES / (1024.0 * 1024.0),
        GATE_OUT_DIM * sizeof(float));
    return 0;
}

void expert_scratch_destroy(VulkanCtx *vk, ExpertScratch *s) {
    if (!vk || !vk->device) return;
    vkDeviceWaitIdle(vk->device);
    vk_free_buffer(vk, s->w_gate, s->w_gate_mem);
    vk_free_buffer(vk, s->w_up,   s->w_up_mem);
    vk_free_buffer(vk, s->w_down, s->w_down_mem);
    vk_free_buffer(vk, s->gate_out, s->gate_mem);
    vk_free_buffer(vk, s->up_out,   s->up_mem);
    vk_free_buffer(vk, s->intermediate, s->inter_mem);
    memset(s, 0, sizeof(*s));
}

/* ============================================================================
 * Kernel loading
 * ============================================================================ */

int expert_kernels_load(VulkanCtx *vk, const char *shader_dir, ExpertKernels *k) {
    char p[1024];
    memset(k, 0, sizeof(*k));

    snprintf(p, sizeof(p), "%s/dequant_q4.spv", shader_dir);
    if (vk_kernel_load(vk, p, /*bindings=*/4,
                       /*pc=*/7 * sizeof(uint32_t),
                       "dequant_q4", &k->dequant_q4) != 0) return -1;

    snprintf(p, sizeof(p), "%s/moe_matmul.spv", shader_dir);
    if (vk_kernel_load(vk, p, /*bindings=*/3,
                       /*pc=*/2 * sizeof(uint32_t),
                       "moe_matmul", &k->moe_matmul) != 0) return -1;

    snprintf(p, sizeof(p), "%s/silu_mul.spv", shader_dir);
    if (vk_kernel_load(vk, p, /*bindings=*/3,
                       /*pc=*/1 * sizeof(uint32_t),
                       "silu_mul", &k->silu_mul) != 0) return -1;

    return 0;
}

void expert_kernels_destroy(VulkanCtx *vk, ExpertKernels *k) {
    vk_kernel_destroy(vk, &k->dequant_q4);
    vk_kernel_destroy(vk, &k->moe_matmul);
    vk_kernel_destroy(vk, &k->silu_mul);
}

/* ============================================================================
 * The fused forward pass
 * ============================================================================ */

static int run_dequant(VulkanCtx *vk, ExpertKernels *k,
                       VkBuffer expert_packed, VkBuffer dequant_out,
                       uint32_t num_groups,
                       uint32_t w_off, uint32_t s_off, uint32_t b_off) {
    struct {
        uint32_t num_groups, group_size, packed_per_group;
        uint32_t w_start, s_start, b_start, out_start;
    } pc = {
        .num_groups       = num_groups,
        .group_size       = GROUP_SIZE,
        .packed_per_group = GROUP_SIZE / 8u,
        .w_start          = w_off,
        .s_start          = s_off,
        .b_start          = b_off,
        .out_start        = 0,
    };
    /* Bindings: W=expert_packed, S=expert_packed, B=expert_packed, O=dequant_out
     * (all 3 input bindings reference the same physical buffer at different offsets) */
    VkBuffer bufs[4] = { expert_packed, expert_packed, expert_packed, dequant_out };
    return vk_kernel_dispatch(vk, &k->dequant_q4, bufs, 4, &pc, sizeof(pc),
                              num_groups, 1, 1);
}

static int run_matmul(VulkanCtx *vk, ExpertKernels *k,
                      VkBuffer w, VkBuffer x, VkBuffer y,
                      uint32_t in_dim, uint32_t out_dim) {
    struct { uint32_t in_dim, out_dim; } pc = { in_dim, out_dim };
    VkBuffer bufs[3] = { w, x, y };
    uint32_t gx = (out_dim + 63u) / 64u;
    return vk_kernel_dispatch(vk, &k->moe_matmul, bufs, 3, &pc, sizeof(pc), gx, 1, 1);
}

static int run_silu_mul(VulkanCtx *vk, ExpertKernels *k,
                        VkBuffer g, VkBuffer u, VkBuffer out, uint32_t n) {
    struct { uint32_t n; } pc = { n };
    VkBuffer bufs[3] = { g, u, out };
    uint32_t gx = (n + 63u) / 64u;
    return vk_kernel_dispatch(vk, &k->silu_mul, bufs, 3, &pc, sizeof(pc), gx, 1, 1);
}

int fused_expert_forward(VulkanCtx     *vk,
                         ExpertKernels *k,
                         ExpertScratch *s,
                         VkBuffer expert_packed,
                         VkBuffer hidden_in,
                         VkBuffer hidden_out) {
    /* 1) Dequant gate_proj */
    if (run_dequant(vk, k, expert_packed, s->w_gate, GATE_NUM_GROUPS,
                    U32_OFF(GATE_W_OFF), U32_OFF(GATE_S_OFF), U32_OFF(GATE_B_OFF)) != 0) return -1;
    /* 2) Dequant up_proj */
    if (run_dequant(vk, k, expert_packed, s->w_up, GATE_NUM_GROUPS,
                    U32_OFF(UP_W_OFF),   U32_OFF(UP_S_OFF),   U32_OFF(UP_B_OFF)) != 0) return -1;
    /* 3) Dequant down_proj */
    if (run_dequant(vk, k, expert_packed, s->w_down, DOWN_NUM_GROUPS,
                    U32_OFF(DOWN_W_OFF), U32_OFF(DOWN_S_OFF), U32_OFF(DOWN_B_OFF)) != 0) return -1;

    /* 4) gate = W_gate · hidden_in */
    if (run_matmul(vk, k, s->w_gate, hidden_in, s->gate_out, GATE_IN_DIM, GATE_OUT_DIM) != 0) return -1;
    /* 5) up   = W_up   · hidden_in */
    if (run_matmul(vk, k, s->w_up,   hidden_in, s->up_out,   GATE_IN_DIM, GATE_OUT_DIM) != 0) return -1;

    /* 6) intermediate = silu(gate) * up */
    if (run_silu_mul(vk, k, s->gate_out, s->up_out, s->intermediate, GATE_OUT_DIM) != 0) return -1;

    /* 7) hidden_out = W_down · intermediate */
    if (run_matmul(vk, k, s->w_down, s->intermediate, hidden_out, DOWN_IN_DIM, DOWN_OUT_DIM) != 0) return -1;

    return 0;
}

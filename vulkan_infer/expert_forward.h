/*
 * expert_forward.h — fused expert MLP forward pass on Vulkan.
 *
 * One expert = (gate_proj, up_proj, down_proj) — a SwiGLU MLP:
 *
 *     gate          = W_gate × hidden_in              [4096 → 1024]
 *     up            = W_up   × hidden_in              [4096 → 1024]
 *     intermediate  = silu(gate) * up                 [1024]
 *     hidden_out    = W_down × intermediate           [1024 → 4096]
 *
 * Per expert we run 7 GPU dispatches:
 *   3× dequant_q4 (gate/up/down weights)  +
 *   2× moe_matmul (gate, up outputs)      +
 *   1× silu_mul                           +
 *   1× moe_matmul (down output)
 *
 * The dequant outputs are large (16 MB each = ~48 MB total per expert) and
 * live in a pre-allocated ExpertScratch — allocated once at session init,
 * reused for every expert load. This is the same "pre-allocate, reuse"
 * discipline as the SSD staging pool.
 */

#ifndef WHAI_EXPERT_FORWARD_H
#define WHAI_EXPERT_FORWARD_H

#include "vulkan_ctx.h"
#include "vk_kernel.h"
#include "whai_types.h"

/* Pre-allocated scratch buffers for one expert's compute. */
typedef struct {
    /* Dequantised float32 weight matrices */
    VkBuffer        w_gate, w_up, w_down;
    VkDeviceMemory  w_gate_mem, w_up_mem, w_down_mem;

    /* Activations between matmuls */
    VkBuffer        gate_out, up_out, intermediate;
    VkDeviceMemory  gate_mem,  up_mem,  inter_mem;
} ExpertScratch;

/* Kernel handles loaded once per session. */
typedef struct {
    VulkanKernel dequant_q4;
    VulkanKernel moe_matmul;
    VulkanKernel silu_mul;
} ExpertKernels;

int  expert_scratch_init   (VulkanCtx *vk, ExpertScratch *s);
void expert_scratch_destroy(VulkanCtx *vk, ExpertScratch *s);

int  expert_kernels_load   (VulkanCtx *vk, const char *shader_dir, ExpertKernels *k);
void expert_kernels_destroy(VulkanCtx *vk, ExpertKernels *k);

/* Run one expert's forward pass.
 *   expert_packed: 7 MB packed expert (output of pread → staging copy)
 *   hidden_in:     VkBuffer holding the float32[HIDDEN_DIM] input
 *   hidden_out:    VkBuffer where float32[HIDDEN_DIM] output is written
 *
 * All buffers must already be in their final memory locations (device-local).
 * Synchronous: each dispatch is fence-waited internally for v0.1.
 */
int fused_expert_forward(VulkanCtx     *vk,
                         ExpertKernels *k,
                         ExpertScratch *scratch,
                         VkBuffer expert_packed,
                         VkBuffer hidden_in,
                         VkBuffer hidden_out);

#endif /* WHAI_EXPERT_FORWARD_H */

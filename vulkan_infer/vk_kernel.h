/*
 * vk_kernel.h — generic Vulkan compute-kernel runner.
 *
 * Loads a SPIR-V file, builds a VkPipeline with N storage-buffer bindings
 * and an optional push-constant block, and dispatches it on a set of buffers.
 *
 * Used by:
 *  - tests/test_dequant_gpu.c, test_moe_matmul_gpu.c (validation)
 *  - infer.c steps 3.5+ (the real inference path)
 *
 * Synchronous dispatch (waits on fence) is provided for tests; the real
 * inference path will use async submit + the existing ExpertStagingPool fences.
 */

#ifndef WHAI_VK_KERNEL_H
#define WHAI_VK_KERNEL_H

#include "whai_types.h"
#include "vulkan_ctx.h"

#define VK_KERNEL_MAX_BINDINGS  8

typedef struct {
    VkShaderModule         module;
    VkDescriptorSetLayout  set_layout;
    VkPipelineLayout       pipeline_layout;
    VkPipeline             pipeline;
    uint32_t               num_bindings;
    uint32_t               pc_size;        /* push-constant block size in bytes; 0 = none */
    char                   name[64];       /* debug label */
} VulkanKernel;

/* Load a compiled SPIR-V file, build descriptor + pipeline layouts and pipeline.
 * All bindings are STORAGE_BUFFER, compute stage.
 * pc_size == 0 means no push constants. */
int  vk_kernel_load(VulkanCtx *ctx,
                    const char *spv_path,
                    uint32_t num_bindings,
                    uint32_t pc_size,
                    const char *debug_name,
                    VulkanKernel *out);

void vk_kernel_destroy(VulkanCtx *ctx, VulkanKernel *k);

/* Synchronous dispatch:
 *   1. Allocate descriptor set from ctx->desc_pool
 *   2. Write `num_bindings` storage-buffer descriptors
 *   3. Record + submit one command buffer:
 *        bind pipeline → bind dset → push constants → vkCmdDispatch(gx,gy,gz)
 *   4. Wait on fence
 *   5. Free descriptor set
 *
 * Returns 0 on success. Buffer[i] is bound to layout binding i (sequential 0..N-1).
 */
int  vk_kernel_dispatch(VulkanCtx     *ctx,
                        VulkanKernel  *k,
                        const VkBuffer *buffers,
                        uint32_t num_buffers,
                        const void *push_constants,
                        uint32_t pc_size,
                        uint32_t gx, uint32_t gy, uint32_t gz);

#endif /* WHAI_VK_KERNEL_H */

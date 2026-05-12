/*
 * vulkan_ctx.h — Vulkan setup and the expert staging buffer pool
 *
 * The staging pool is the architectural bridge that replaces Metal's
 * unified-memory mmap→MTLBuffer trick on discrete-GPU Linux:
 *
 *   I/O thread pread() ──► host-coherent VkBuffer (persistently mapped)
 *                                │
 *                                │ vkCmdCopyBuffer (one submit, K regions)
 *                                ▼
 *                          device-local VkBuffer  ◄── compute shader reads
 *
 * Both buffers per slot are allocated ONCE at session init and reused
 * for every expert load. We never allocate per-token.
 */

#ifndef WHAI_VULKAN_CTX_H
#define WHAI_VULKAN_CTX_H

#include "whai_types.h"

/* Lifecycle */
int  vk_ctx_init(VulkanCtx *ctx, int enable_validation);
void vk_ctx_destroy(VulkanCtx *ctx);

/* Buffer helpers */
int  vk_alloc_buffer(VulkanCtx *ctx, size_t size,
                     VkBufferUsageFlags usage,
                     VkMemoryPropertyFlags props,
                     VkBuffer *out_buf, VkDeviceMemory *out_mem,
                     void **out_mapped);

void vk_free_buffer(VulkanCtx *ctx, VkBuffer buf, VkDeviceMemory mem);

/* Staging pool: allocates 2 × MAX_K expert slots */
int  staging_pool_init(VulkanCtx *ctx, ExpertStagingPool *pool);
void staging_pool_destroy(VulkanCtx *ctx, ExpertStagingPool *pool);

/* Submit vkCmdCopyBuffer for K slots staging set → device.
 * Returns immediately; caller waits on copy_fence[k] when needed. */
int  staging_submit_copies(VulkanCtx *ctx, ExpertStagingPool *pool, int K);

/* Block until all K outstanding copies for the staging set finish. */
int  staging_wait_copies(VulkanCtx *ctx, ExpertStagingPool *pool, int K);

/* Swap active and staging sets (called at layer boundary). */
void staging_swap_sets(ExpertStagingPool *pool);

#endif /* WHAI_VULKAN_CTX_H */

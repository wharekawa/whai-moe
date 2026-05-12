/*
 * vulkan_ctx.c — Vulkan setup and the expert staging buffer pool
 *
 * Init sequence:
 *   vkCreateInstance               (validation layers if requested)
 *   vkEnumeratePhysicalDevices     (pick first with COMPUTE_BIT)
 *   vkGetPhysicalDeviceMemoryProps (resolve host-coherent + device-local idxs)
 *   vkCreateDevice                 (one compute queue)
 *   vkCreateCommandPool / vkCreateDescriptorPool / vkCreatePipelineCache
 *
 * Staging pool init then loops MAX_K × 2 slots, allocating:
 *   - host VkBuffer + host_coherent VkDeviceMemory + persistent map
 *   - device VkBuffer + device_local VkDeviceMemory
 * Plus per-slot copy command buffer + fence.
 */

#include "vulkan_ctx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK_CHECK(call) do {                                            \
    VkResult _r = (call);                                              \
    if (_r != VK_SUCCESS) {                                            \
        fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n",             \
                _r, __FILE__, __LINE__, #call);                        \
        return -1;                                                     \
    }                                                                  \
} while (0)

/* ============================================================================
 * Physical device + queue family selection
 * ============================================================================ */

static int pick_physical_device(VulkanCtx *ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(ctx->instance, &n, NULL));
    if (n == 0) {
        fprintf(stderr, "No Vulkan physical devices found\n");
        return -1;
    }
    VkPhysicalDevice *devs = calloc(n, sizeof(VkPhysicalDevice));
    VK_CHECK(vkEnumeratePhysicalDevices(ctx->instance, &n, devs));

    /* Prefer a discrete GPU; fall back to any device with compute. */
    int picked = -1;
    int picked_is_discrete = 0;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, NULL);
        VkQueueFamilyProperties *qfs = calloc(qn, sizeof(VkQueueFamilyProperties));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qfs);
        int has_compute_qf = -1;
        for (uint32_t q = 0; q < qn; q++) {
            if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { has_compute_qf = (int)q; break; }
        }
        free(qfs);
        if (has_compute_qf < 0) continue;
        int is_discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        if (picked < 0 || (is_discrete && !picked_is_discrete)) {
            picked = (int)i;
            ctx->compute_qf = (uint32_t)has_compute_qf;
            picked_is_discrete = is_discrete;
            ctx->max_workgroup_size = props.limits.maxComputeWorkGroupInvocations;
            ctx->max_alloc_size     = props.limits.maxMemoryAllocationCount > 0
                                      ? (uint64_t)props.limits.maxStorageBufferRange : 0;
            fprintf(stderr, "[vk] candidate: %s (type=%d qf=%u)\n",
                    props.deviceName, (int)props.deviceType, ctx->compute_qf);
        }
    }
    if (picked < 0) { fprintf(stderr, "No compute-capable GPU\n"); free(devs); return -1; }
    ctx->phys_dev = devs[picked];
    free(devs);
    return 0;
}

/* ============================================================================
 * Memory type resolution: cache the indices we need so the hot path is O(1)
 * ============================================================================ */

static int find_memory_type(VulkanCtx *ctx, uint32_t type_bits,
                            VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys_dev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            return (int)i;
        }
    }
    return -1;
}

static int resolve_memory_indices(VulkanCtx *ctx) {
    /* Use a 1-byte probe buffer to learn typeBits for STORAGE/TRANSFER usage. */
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = 1,
        .usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                     | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                     | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer probe;
    VK_CHECK(vkCreateBuffer(ctx->device, &bci, NULL, &probe));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, probe, &mr);
    vkDestroyBuffer(ctx->device, probe, NULL);

    ctx->host_coherent_idx = find_memory_type(ctx, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    ctx->device_local_idx  = find_memory_type(ctx, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ctx->host_coherent_idx < 0 || ctx->device_local_idx < 0) {
        fprintf(stderr, "vk: required memory types missing (host_coherent=%d device_local=%d)\n",
                ctx->host_coherent_idx, ctx->device_local_idx);
        return -1;
    }
    fprintf(stderr, "[vk] memory types: host_coherent=%d device_local=%d\n",
            ctx->host_coherent_idx, ctx->device_local_idx);
    return 0;
}

/* ============================================================================
 * Public init / destroy
 * ============================================================================ */

int vk_ctx_init(VulkanCtx *ctx, int enable_validation) {
    memset(ctx, 0, sizeof(*ctx));

    const char *val_layers[]   = { "VK_LAYER_KHRONOS_validation" };
    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "whai-moe",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName        = "whai",
        .engineVersion      = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion         = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo        = &app,
        .enabledLayerCount       = enable_validation ? 1 : 0,
        .ppEnabledLayerNames     = enable_validation ? val_layers : NULL,
    };
    VK_CHECK(vkCreateInstance(&ici, NULL, &ctx->instance));

    if (pick_physical_device(ctx) != 0) return -1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->compute_qf,
        .queueCount       = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos    = &qci,
    };
    VK_CHECK(vkCreateDevice(ctx->phys_dev, &dci, NULL, &ctx->device));
    vkGetDeviceQueue(ctx->device, ctx->compute_qf, 0, &ctx->compute_q);

    if (resolve_memory_indices(ctx) != 0) return -1;

    VkCommandPoolCreateInfo cpi = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->compute_qf,
    };
    VK_CHECK(vkCreateCommandPool(ctx->device, &cpi, NULL, &ctx->cmd_pool));

    /* Generous descriptor pool — we have <30 distinct pipelines × few sets each */
    VkDescriptorPoolSize pool_sizes[] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,  64 },
    };
    VkDescriptorPoolCreateInfo dpi = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets       = 128,
        .poolSizeCount = 2,
        .pPoolSizes    = pool_sizes,
    };
    VK_CHECK(vkCreateDescriptorPool(ctx->device, &dpi, NULL, &ctx->desc_pool));

    VkPipelineCacheCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    VK_CHECK(vkCreatePipelineCache(ctx->device, &pci, NULL, &ctx->pipeline_cache));

    fprintf(stderr, "[vk] init complete\n");
    return 0;
}

void vk_ctx_destroy(VulkanCtx *ctx) {
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        if (ctx->pipeline_cache) vkDestroyPipelineCache(ctx->device, ctx->pipeline_cache, NULL);
        if (ctx->desc_pool)      vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->cmd_pool)       vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * Generic buffer allocator
 * ============================================================================ */

int vk_alloc_buffer(VulkanCtx *ctx, size_t size,
                    VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags props,
                    VkBuffer *out_buf, VkDeviceMemory *out_mem,
                    void **out_mapped) {
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size,
        .usage       = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(ctx->device, &bci, NULL, out_buf));

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, *out_buf, &mr);

    int mem_idx = find_memory_type(ctx, mr.memoryTypeBits, props);
    if (mem_idx < 0) {
        fprintf(stderr, "vk_alloc_buffer: no memory type for props 0x%x\n", props);
        vkDestroyBuffer(ctx->device, *out_buf, NULL);
        return -1;
    }

    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = (uint32_t)mem_idx,
    };
    VK_CHECK(vkAllocateMemory(ctx->device, &mai, NULL, out_mem));
    VK_CHECK(vkBindBufferMemory(ctx->device, *out_buf, *out_mem, 0));

    if (out_mapped) {
        VK_CHECK(vkMapMemory(ctx->device, *out_mem, 0, VK_WHOLE_SIZE, 0, out_mapped));
    }
    return 0;
}

void vk_free_buffer(VulkanCtx *ctx, VkBuffer buf, VkDeviceMemory mem) {
    if (buf) vkDestroyBuffer(ctx->device, buf, NULL);
    if (mem) vkFreeMemory(ctx->device, mem, NULL);
}

/* ============================================================================
 * Expert staging pool
 * ============================================================================ */

static int init_slot(VulkanCtx *ctx, ExpertSlot *s) {
    s->capacity = EXPERT_SIZE;
    if (vk_alloc_buffer(ctx, EXPERT_SIZE,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &s->host_buf, &s->host_mem, &s->mapped) != 0) return -1;
    if (vk_alloc_buffer(ctx, EXPERT_SIZE,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            &s->device_buf, &s->device_mem, NULL) != 0) return -1;
    return 0;
}

int staging_pool_init(VulkanCtx *ctx, ExpertStagingPool *pool) {
    memset(pool, 0, sizeof(*pool));
    for (int k = 0; k < MAX_K; k++) {
        if (init_slot(ctx, &pool->slots_A[k]) != 0) return -1;
        if (init_slot(ctx, &pool->slots_B[k]) != 0) return -1;
    }
    pool->active  = pool->slots_A;
    pool->staging = pool->slots_B;

    /* Per-slot copy command buffer + fence (MAX_K of each) */
    VkCommandBufferAllocateInfo cbi = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = ctx->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = MAX_K,
    };
    VK_CHECK(vkAllocateCommandBuffers(ctx->device, &cbi, pool->copy_cmd));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (int k = 0; k < MAX_K; k++) {
        VK_CHECK(vkCreateFence(ctx->device, &fci, NULL, &pool->copy_fence[k]));
    }

    fprintf(stderr, "[staging] %d slots × 2 sets = %d × %u bytes "
                    "host-coherent + device-local (%.1f MB host + %.1f MB VRAM)\n",
            MAX_K, MAX_K * 2, EXPERT_SIZE,
            (double)(MAX_K * 2 * EXPERT_SIZE) / (1024.0 * 1024.0),
            (double)(MAX_K * 2 * EXPERT_SIZE) / (1024.0 * 1024.0));
    return 0;
}

void staging_pool_destroy(VulkanCtx *ctx, ExpertStagingPool *pool) {
    if (!ctx->device) return;
    vkDeviceWaitIdle(ctx->device);
    for (int k = 0; k < MAX_K; k++) {
        if (pool->copy_fence[k]) vkDestroyFence(ctx->device, pool->copy_fence[k], NULL);
        ExpertSlot *a = &pool->slots_A[k];
        ExpertSlot *b = &pool->slots_B[k];
        if (a->mapped) vkUnmapMemory(ctx->device, a->host_mem);
        if (b->mapped) vkUnmapMemory(ctx->device, b->host_mem);
        vk_free_buffer(ctx, a->host_buf,   a->host_mem);
        vk_free_buffer(ctx, a->device_buf, a->device_mem);
        vk_free_buffer(ctx, b->host_buf,   b->host_mem);
        vk_free_buffer(ctx, b->device_buf, b->device_mem);
    }
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, MAX_K, pool->copy_cmd);
    memset(pool, 0, sizeof(*pool));
}

int staging_submit_copies(VulkanCtx *ctx, ExpertStagingPool *pool, int K) {
    for (int k = 0; k < K; k++) {
        ExpertSlot *s = &pool->staging[k];
        VkCommandBuffer cb = pool->copy_cmd[k];
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = s->capacity };
        vkCmdCopyBuffer(cb, s->host_buf, s->device_buf, 1, &region);
        VK_CHECK(vkEndCommandBuffer(cb));

        VK_CHECK(vkResetFences(ctx->device, 1, &pool->copy_fence[k]));
        VkSubmitInfo si = {
            .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers    = &cb,
        };
        VK_CHECK(vkQueueSubmit(ctx->compute_q, 1, &si, pool->copy_fence[k]));
    }
    return K;
}

int staging_wait_copies(VulkanCtx *ctx, ExpertStagingPool *pool, int K) {
    if (K <= 0) return 0;
    VK_CHECK(vkWaitForFences(ctx->device, K, pool->copy_fence, VK_TRUE, UINT64_MAX));
    return K;
}

void staging_swap_sets(ExpertStagingPool *pool) {
    ExpertSlot *tmp = pool->active;
    pool->active    = pool->staging;
    pool->staging   = tmp;
}

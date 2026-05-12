/*
 * vk_kernel.c — generic Vulkan compute-kernel runner.
 *
 * Boilerplate is concentrated here so the rest of the engine never has to
 * call vkCreateShaderModule / vkCreateDescriptorSetLayout / etc. directly.
 */

#define _GNU_SOURCE
#include "vk_kernel.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define VK_CHECK(call) do {                                            \
    VkResult _r = (call);                                              \
    if (_r != VK_SUCCESS) {                                            \
        fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n",             \
                _r, __FILE__, __LINE__, #call);                        \
        return -1;                                                     \
    }                                                                  \
} while (0)

/* ============================================================================
 * SPIR-V loader
 * ============================================================================ */

static int read_spv(const char *path, uint32_t **out_data, size_t *out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "vk_kernel: cannot open %s: %s\n", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    if (st.st_size <= 0 || st.st_size % 4 != 0) {
        fprintf(stderr, "vk_kernel: %s has invalid SPV size %ld\n", path, (long)st.st_size);
        close(fd);
        return -1;
    }
    void *buf = malloc((size_t)st.st_size);
    if (!buf) { close(fd); return -1; }
    if (read(fd, buf, (size_t)st.st_size) != st.st_size) { free(buf); close(fd); return -1; }
    close(fd);
    *out_data = (uint32_t *)buf;
    *out_size = (size_t)st.st_size;
    return 0;
}

/* ============================================================================
 * Pipeline / layout creation
 * ============================================================================ */

static int build_set_layout(VkDevice dev, uint32_t n, VkDescriptorSetLayout *out) {
    VkDescriptorSetLayoutBinding bindings[VK_KERNEL_MAX_BINDINGS];
    for (uint32_t i = 0; i < n; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding         = i,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = n,
        .pBindings    = bindings,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, out));
    return 0;
}

static int build_pipeline_layout(VkDevice dev, VkDescriptorSetLayout dsl,
                                 uint32_t pc_size, VkPipelineLayout *out) {
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0,
        .size       = pc_size,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1,
        .pSetLayouts            = &dsl,
        .pushConstantRangeCount = pc_size > 0 ? 1 : 0,
        .pPushConstantRanges    = pc_size > 0 ? &pcr : NULL,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, out));
    return 0;
}

/* ============================================================================
 * Public: load / destroy
 * ============================================================================ */

int vk_kernel_load(VulkanCtx *ctx,
                   const char *spv_path,
                   uint32_t num_bindings,
                   uint32_t pc_size,
                   const char *debug_name,
                   VulkanKernel *out) {
    if (num_bindings > VK_KERNEL_MAX_BINDINGS) {
        fprintf(stderr, "vk_kernel: %u bindings exceeds VK_KERNEL_MAX_BINDINGS=%d\n",
                num_bindings, VK_KERNEL_MAX_BINDINGS);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (debug_name) {
        strncpy(out->name, debug_name, sizeof(out->name) - 1);
    }
    out->num_bindings = num_bindings;
    out->pc_size      = pc_size;

    uint32_t *spv_data = NULL;
    size_t    spv_size = 0;
    if (read_spv(spv_path, &spv_data, &spv_size) != 0) return -1;

    VkShaderModuleCreateInfo smci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_size,
        .pCode    = spv_data,
    };
    VkResult r = vkCreateShaderModule(ctx->device, &smci, NULL, &out->module);
    free(spv_data);
    if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateShaderModule failed %d\n", r); return -1; }

    if (build_set_layout(ctx->device, num_bindings, &out->set_layout) != 0) return -1;
    if (build_pipeline_layout(ctx->device, out->set_layout, pc_size, &out->pipeline_layout) != 0) return -1;

    VkComputePipelineCreateInfo cpci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = out->pipeline_layout,
        .stage  = {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = out->module,
            .pName  = "main",
        },
    };
    VK_CHECK(vkCreateComputePipelines(ctx->device, ctx->pipeline_cache, 1, &cpci, NULL, &out->pipeline));

    fprintf(stderr, "[vk_kernel] loaded %s (bindings=%u, pc=%u) from %s\n",
            out->name, num_bindings, pc_size, spv_path);
    return 0;
}

void vk_kernel_destroy(VulkanCtx *ctx, VulkanKernel *k) {
    if (!k || !ctx || !ctx->device) return;
    if (k->pipeline)        vkDestroyPipeline(ctx->device, k->pipeline, NULL);
    if (k->pipeline_layout) vkDestroyPipelineLayout(ctx->device, k->pipeline_layout, NULL);
    if (k->set_layout)      vkDestroyDescriptorSetLayout(ctx->device, k->set_layout, NULL);
    if (k->module)          vkDestroyShaderModule(ctx->device, k->module, NULL);
    memset(k, 0, sizeof(*k));
}

/* ============================================================================
 * Public: dispatch (synchronous)
 * ============================================================================ */

int vk_kernel_dispatch(VulkanCtx     *ctx,
                       VulkanKernel  *k,
                       const VkBuffer *buffers,
                       uint32_t num_buffers,
                       const void *push_constants,
                       uint32_t pc_size,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
    if (num_buffers != k->num_bindings) {
        fprintf(stderr, "vk_kernel_dispatch: bound %u buffers but kernel expects %u\n",
                num_buffers, k->num_bindings);
        return -1;
    }

    /* 1) Descriptor set */
    VkDescriptorSetAllocateInfo dsai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = ctx->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &k->set_layout,
    };
    VkDescriptorSet dset;
    VK_CHECK(vkAllocateDescriptorSets(ctx->device, &dsai, &dset));

    VkDescriptorBufferInfo binfos[VK_KERNEL_MAX_BINDINGS];
    VkWriteDescriptorSet   writes[VK_KERNEL_MAX_BINDINGS];
    for (uint32_t i = 0; i < num_buffers; i++) {
        binfos[i] = (VkDescriptorBufferInfo){
            .buffer = buffers[i],
            .offset = 0,
            .range  = VK_WHOLE_SIZE,
        };
        writes[i] = (VkWriteDescriptorSet){
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = dset,
            .dstBinding      = i,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo     = &binfos[i],
        };
    }
    vkUpdateDescriptorSets(ctx->device, num_buffers, writes, 0, NULL);

    /* 2) Command buffer */
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = ctx->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(ctx->device, &cbai, &cb));

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline_layout,
                            0, 1, &dset, 0, NULL);
    if (pc_size > 0) {
        vkCmdPushConstants(cb, k->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, pc_size, push_constants);
    }
    vkCmdDispatch(cb, gx, gy, gz);
    VK_CHECK(vkEndCommandBuffer(cb));

    /* 3) Submit + wait */
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    VK_CHECK(vkCreateFence(ctx->device, &fci, NULL, &fence));

    VkSubmitInfo si = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &cb,
    };
    VK_CHECK(vkQueueSubmit(ctx->compute_q, 1, &si, fence));
    VK_CHECK(vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, UINT64_MAX));

    /* 4) Cleanup */
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cb);
    vkFreeDescriptorSets(ctx->device, ctx->desc_pool, 1, &dset);
    return 0;
}

/*
 * weights.h — Non-expert weights: mmap model_weights.bin + JSON manifest
 *
 * Flash-MoE leaves these mmap'd and accesses them as a Metal buffer thanks
 * to unified memory.  On dGPU Linux we copy the entire mmap to a device-local
 * VkBuffer at startup (5.5 GB → VRAM, fits in RTX 5050's 8 GB with margin).
 */

#ifndef WHAI_WEIGHTS_H
#define WHAI_WEIGHTS_H

#include "whai_types.h"

WeightFile *weights_open(VulkanCtx *vk,
                         const char *bin_path,
                         const char *json_path,
                         int upload_to_device);
void        weights_close(VulkanCtx *vk, WeightFile *wf);

void        *weights_host_ptr(WeightFile *wf, const char *tensor_name);
TensorInfo  *weights_info(WeightFile *wf, const char *tensor_name);

#endif /* WHAI_WEIGHTS_H */

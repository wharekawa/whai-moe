/*
 * expert_stream.h — SSD → host-coherent → device-local expert pipeline
 *
 * Given K expert indices for a layer, this module:
 *   1. Issues parallel pread() via io_pool into pool.staging slots' mapped ptrs
 *   2. (sync wait) — or — returns a handle for async wait
 *   3. Submits vkCmdCopyBuffer host→device for each slot
 *   4. Caller waits on staging copy fences before launching expert compute
 *
 * v0.1: synchronous expert load.
 * v0.1+: async overlap = io_pool_start before GPU "shared expert" work, then
 *        io_pool_wait + staging_submit_copies just before CMD3 of this layer.
 */

#ifndef WHAI_EXPERT_STREAM_H
#define WHAI_EXPERT_STREAM_H

#include "whai_types.h"

/* Open the 60 packed_experts/layer_XX.bin files; mmap each + keep fd. */
int  expert_files_open(LayerExpertFile *files, const char *model_path);
void expert_files_close(LayerExpertFile *files);

/* Synchronous: load K experts for layer into pool->staging, copy to device,
 * wait for copies, swap sets so they become pool->active. */
int  expert_load_sync(WhaiCtx *ctx, int layer, int K, const int *expert_indices);

/* Async pair: kicks off pread, returns immediately. */
int  expert_load_start(WhaiCtx *ctx, int layer, int K, const int *expert_indices);
/* Joins pread, submits vkCmdCopyBuffer, waits on copies, swaps sets. */
int  expert_load_finish(WhaiCtx *ctx, int K);

#endif /* WHAI_EXPERT_STREAM_H */

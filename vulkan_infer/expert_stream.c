/*
 * expert_stream.c — Per-layer expert file mgmt + staging pipeline driver
 */

#define _GNU_SOURCE
#include "expert_stream.h"
#include "io_pool.h"
#include "vulkan_ctx.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int expert_files_open(LayerExpertFile *files, const char *model_path) {
    int opened = 0;
    for (int i = 0; i < NUM_LAYERS; i++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/packed_experts/layer_%02d.bin", model_path, i);
        files[i].fd        = open(path, O_RDONLY);
        files[i].mmap_base = NULL;
        files[i].mmap_size = 0;
        if (files[i].fd < 0) continue;
        struct stat st;
        if (fstat(files[i].fd, &st) == 0 && st.st_size > 0) {
            /* posix_fadvise: experts are random-access by offset (different
             * per-token), so don't waste bandwidth on readahead. */
            posix_fadvise(files[i].fd, 0, 0, POSIX_FADV_RANDOM);
            void *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, files[i].fd, 0);
            if (m != MAP_FAILED) {
                files[i].mmap_base = m;
                files[i].mmap_size = (size_t)st.st_size;
            }
        }
        opened++;
    }
    fprintf(stderr, "[experts] %d/%d layer files opened\n", opened, NUM_LAYERS);
    return opened;
}

void expert_files_close(LayerExpertFile *files) {
    for (int i = 0; i < NUM_LAYERS; i++) {
        if (files[i].mmap_base) munmap(files[i].mmap_base, files[i].mmap_size);
        if (files[i].fd >= 0)   close(files[i].fd);
        files[i].mmap_base = NULL;
        files[i].mmap_size = 0;
        files[i].fd        = -1;
    }
}

/* Build IOTask vector pointing at staging set's mapped pointers. */
static void build_tasks(WhaiCtx *ctx, int layer, int K, const int *idx,
                        IOTask *out) {
    for (int k = 0; k < K; k++) {
        out[k].fd     = ctx->layer_files[layer].fd;
        out[k].dst    = ctx->staging.staging[k].mapped;
        out[k].offset = (off_t)idx[k] * (off_t)EXPERT_SIZE;
        out[k].size   = EXPERT_SIZE;
        out[k].result = 0;
    }
}

int expert_load_sync(WhaiCtx *ctx, int layer, int K, const int *expert_indices) {
    if (K <= 0 || K > MAX_K) return -1;
    IOTask tasks[MAX_K];
    build_tasks(ctx, layer, K, expert_indices, tasks);
    int loaded = io_pool_dispatch(&ctx->iop, tasks, K);
    if (loaded != K) {
        fprintf(stderr, "[expert] layer=%d short read: %d/%d ok\n", layer, loaded, K);
    }
    if (staging_submit_copies(&ctx->vk, &ctx->staging, K) != K) return -1;
    if (staging_wait_copies(&ctx->vk, &ctx->staging, K) != K)   return -1;
    staging_swap_sets(&ctx->staging);
    ctx->staging.active_K = K;
    return loaded;
}

int expert_load_start(WhaiCtx *ctx, int layer, int K, const int *expert_indices) {
    if (K <= 0 || K > MAX_K) return -1;
    static IOTask tasks[MAX_K];   /* lives until io_pool_wait, then irrelevant */
    build_tasks(ctx, layer, K, expert_indices, tasks);
    io_pool_start(&ctx->iop, tasks, K);
    return K;
}

int expert_load_finish(WhaiCtx *ctx, int K) {
    int loaded = io_pool_wait(&ctx->iop);
    if (staging_submit_copies(&ctx->vk, &ctx->staging, K) != K) return -1;
    if (staging_wait_copies(&ctx->vk, &ctx->staging, K) != K)   return -1;
    staging_swap_sets(&ctx->staging);
    ctx->staging.active_K = K;
    return loaded;
}

/*
 * weights.c — mmap'd non-expert weight file + simple JSON manifest loader
 *
 * Manifest format (model_weights.json, written by scripts/extract_weights.py):
 *   { "tensors": [
 *       { "name": "...", "offset": N, "size": N, "dtype": "FP16",
 *         "shape": [d0, d1, ...] }, ... ] }
 *
 * We use a minimal hand-rolled JSON parser to avoid a libjson-c dependency
 * for v0.1.  The manifest is small (~30KB) so a quadratic parser is fine.
 *
 * TODO(v0.1): port the JSON parser from Flash-MoE infer.m lines 388-510 verbatim.
 */

#define _GNU_SOURCE
#include "weights.h"
#include "vulkan_ctx.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static TensorManifest *load_manifest_stub(const char *path) {
    /* Stub for v0.1 scaffold; full parser ported in Phase 3. */
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[weights] manifest not found: %s (stub mode)\n", path);
        TensorManifest *m = calloc(1, sizeof(*m));
        return m;
    }
    fclose(f);
    TensorManifest *m = calloc(1, sizeof(*m));
    fprintf(stderr, "[weights] manifest stub: parser ported in Phase 3\n");
    return m;
}

WeightFile *weights_open(VulkanCtx *vk,
                         const char *bin_path,
                         const char *json_path,
                         int upload_to_device) {
    int fd = open(bin_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[weights] cannot open %s: %s\n", bin_path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }

    void *data = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) {
        fprintf(stderr, "[weights] mmap failed: %s\n", strerror(errno));
        return NULL;
    }
    madvise(data, (size_t)st.st_size, MADV_SEQUENTIAL);

    WeightFile *wf = calloc(1, sizeof(*wf));
    wf->data     = data;
    wf->size     = (size_t)st.st_size;
    wf->manifest = load_manifest_stub(json_path);

    fprintf(stderr, "[weights] mmap'd %.2f GB from %s\n", wf->size / 1e9, bin_path);

    if (upload_to_device && vk && vk->device) {
        /* Allocate device-local VkBuffer of the same size, then upload via a
         * temporary staging buffer. v0.1: chunked upload in 256 MB pieces. */
        if (vk_alloc_buffer(vk, wf->size,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                &wf->device_buf, &wf->device_mem, NULL) != 0) {
            fprintf(stderr, "[weights] device-local alloc failed; "
                            "falling back to host-coherent path (slower)\n");
        } else {
            /* TODO(Phase 3): chunked copy with one big staging buffer. */
            fprintf(stderr, "[weights] device-local buffer allocated (%.2f GB)\n",
                    wf->size / 1e9);
        }
    }
    return wf;
}

void weights_close(VulkanCtx *vk, WeightFile *wf) {
    if (!wf) return;
    if (wf->device_buf) vk_free_buffer(vk, wf->device_buf, wf->device_mem);
    if (wf->data)       munmap(wf->data, wf->size);
    if (wf->manifest) {
        for (int i = 0; i < wf->manifest->count; i++) free(wf->manifest->entries[i].name);
        free(wf->manifest->entries);
        free(wf->manifest);
    }
    free(wf);
}

void *weights_host_ptr(WeightFile *wf, const char *name) {
    if (!wf || !wf->manifest) return NULL;
    for (int i = 0; i < wf->manifest->count; i++) {
        if (strcmp(wf->manifest->entries[i].name, name) == 0)
            return (char *)wf->data + wf->manifest->entries[i].offset;
    }
    return NULL;
}

TensorInfo *weights_info(WeightFile *wf, const char *name) {
    if (!wf || !wf->manifest) return NULL;
    for (int i = 0; i < wf->manifest->count; i++) {
        if (strcmp(wf->manifest->entries[i].name, name) == 0)
            return &wf->manifest->entries[i];
    }
    return NULL;
}

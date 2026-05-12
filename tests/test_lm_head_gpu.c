/*
 * test_lm_head_gpu.c — exercises moe_matmul at vocab-scale out_dim.
 *
 * Step 3.8: "lm_head_forward: hidden[4096] → logits[248320]".
 * The LM head is just a matmul. This test confirms the existing moe_matmul
 * shader scales to out_dim = VOCAB_SIZE (= 248320), which dispatches 3880
 * workgroups of 64 threads each.
 *
 * We use in_dim=128 (not 4096) to keep the weight buffer at ~127 MB rather
 * than 4 GB; the tile loop inside moe_matmul is already tested at in_dim=4096
 * in test_moe_matmul_gpu. The new variable here is the workgroup-count axis.
 *
 * Fixture: all-zero weights with non-zero hidden input → all-zero logits.
 * Verifies: no NaN, all outputs exactly zero, dispatch returned cleanly.
 *
 * Exits 77 if no Vulkan device.
 */

#define _GNU_SOURCE
#include "vulkan_ctx.h"
#include "vk_kernel.h"
#include "whai_config.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define EXIT_SKIP 77

static int passed = 0;
static int failed = 0;

static double now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1]
                                      : "../vulkan_infer/shaders/moe_matmul.spv";
    fprintf(stderr, "── test_lm_head_gpu ──\nshader: %s\n", spv_path);

    VulkanCtx vk;
    if (vk_ctx_init(&vk, 0) != 0) {
        fprintf(stderr, "SKIP: no Vulkan device available\n");
        return EXIT_SKIP;
    }

    VulkanKernel k;
    if (vk_kernel_load(&vk, spv_path, /*bindings=*/3, /*pc=*/2 * sizeof(uint32_t),
                       "moe_matmul (lm_head)", &k) != 0) {
        vk_ctx_destroy(&vk);
        return 1;
    }

    const uint32_t IN_DIM  = 128;            /* small to keep weight ~127 MB */
    const uint32_t OUT_DIM = VOCAB_SIZE;     /* 248320 — the real vocab */
    const uint32_t WG_COUNT = (OUT_DIM + 63u) / 64u;     /* = 3880 workgroups */
    fprintf(stderr, "dispatch: in_dim=%u out_dim=%u workgroups=%u\n",
            IN_DIM, OUT_DIM, WG_COUNT);

    size_t w_bytes = (size_t)OUT_DIM * IN_DIM * sizeof(float);
    size_t x_bytes = (size_t)IN_DIM  * sizeof(float);
    size_t y_bytes = (size_t)OUT_DIM * sizeof(float);
    fprintf(stderr, "buffers: weight=%.1f MB, input=%zu B, output=%.1f MB\n",
            w_bytes / (1024.0 * 1024.0), x_bytes, y_bytes / (1024.0 * 1024.0));

    VkBuffer       buf[3];
    VkDeviceMemory mem[3];
    void          *map[3];
    VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                         | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                         | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags P = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (vk_alloc_buffer(&vk, w_bytes, U, P, &buf[0], &mem[0], &map[0]) != 0) {
        fprintf(stderr, "FAIL: cannot allocate %.1f MB weight buffer\n",
                w_bytes / (1024.0 * 1024.0));
        vk_kernel_destroy(&vk, &k);
        vk_ctx_destroy(&vk);
        return 1;
    }
    if (vk_alloc_buffer(&vk, x_bytes, U, P, &buf[1], &mem[1], &map[1]) != 0) goto fail;
    if (vk_alloc_buffer(&vk, y_bytes, U, P, &buf[2], &mem[2], &map[2]) != 0) goto fail;

    /* All-zero weights, non-zero input, poisoned output */
    memset(map[0], 0, w_bytes);
    float *hin = (float *)map[1];
    for (uint32_t i = 0; i < IN_DIM; i++) hin[i] = 1.0f + 0.001f * (float)i;
    memset(map[2], 0xCC, y_bytes);

    /* Dispatch */
    struct { uint32_t in_dim, out_dim; } pc = { IN_DIM, OUT_DIM };
    fprintf(stderr, "Dispatching moe_matmul (1 GEMV of %u rows)...\n", OUT_DIM);
    double t0 = now_ms();
    int rc = vk_kernel_dispatch(&vk, &k, buf, 3, &pc, sizeof(pc),
                                 WG_COUNT, 1, 1);
    double t1 = now_ms();
    if (rc != 0) {
        fprintf(stderr, "vk_kernel_dispatch returned %d\n", rc);
        failed++;
        goto cleanup;
    }
    fprintf(stderr, "dispatch: %.0f ms (%.1f Mops/s)\n",
            t1 - t0,
            (double)OUT_DIM * IN_DIM / 1e6 / ((t1 - t0) / 1000.0));

    /* Verify: every output is exactly 0, no NaN */
    float *logits = (float *)map[2];
    int n_zero = 0, n_nan = 0;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < OUT_DIM; i++) {
        if (isnan(logits[i])) n_nan++;
        else {
            float a = fabsf(logits[i]);
            if (a > max_abs) max_abs = a;
            if (a == 0.0f) n_zero++;
        }
    }
    fprintf(stderr, "n_zero=%d/%u  n_nan=%d  max|out|=%.2e\n",
            n_zero, OUT_DIM, n_nan, max_abs);

    if (n_nan == 0)              passed++; else { failed++; fprintf(stderr, "FAIL: NaN in output\n"); }
    if (n_zero == (int)OUT_DIM)  passed++; else { failed++; fprintf(stderr, "FAIL: not all zero\n"); }
    if (max_abs == 0.0f)         passed++; else { failed++; fprintf(stderr, "FAIL: max|out|>0\n"); }

cleanup:
    for (int i = 0; i < 3; i++) {
        if (map[i]) vkUnmapMemory(vk.device, mem[i]);
        vk_free_buffer(&vk, buf[i], mem[i]);
    }
    vk_kernel_destroy(&vk, &k);
    vk_ctx_destroy(&vk);
    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;

fail:
    vk_kernel_destroy(&vk, &k);
    vk_ctx_destroy(&vk);
    return 1;
}

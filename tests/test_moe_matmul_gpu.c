/*
 * test_moe_matmul_gpu.c — exercises shaders/moe_matmul.comp on the GPU.
 *
 * Three cases:
 *  T1) hand-calc 4×2  : weight=[1,0,0,0, 1,1,1,1], input=[1,2,3,4] → [1, 10]
 *  T2) identity 64×4096 (one workgroup, 16 tile chunks): out[i] = input[i]
 *  T3) identity 128×128 (two workgroups): tests gl_WorkGroupID.x indexing
 *
 * Exits 77 if no Vulkan device.
 */

#define _GNU_SOURCE
#include "vulkan_ctx.h"
#include "vk_kernel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXIT_SKIP 77

static int passed = 0;
static int failed = 0;

static void check_near(float got, float want, float tol, const char *what) {
    if (fabsf(got - want) <= tol) { passed++; }
    else { failed++; fprintf(stderr, "FAIL %s: got %.6f want %.6f\n", what, got, want); }
}

/* ─────────────────────────────────────────────────────────────────────── */

static int run_matmul(VulkanCtx *vk, VulkanKernel *k,
                      const float *w, uint32_t in_dim,
                      const float *x, uint32_t out_dim,
                      float *out_y) {
    size_t w_bytes = (size_t)out_dim * in_dim * sizeof(float);
    size_t x_bytes = (size_t)in_dim * sizeof(float);
    size_t y_bytes = (size_t)out_dim * sizeof(float);

    VkBuffer       buf[3];
    VkDeviceMemory mem[3];
    void          *map[3];
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                             | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                             | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (vk_alloc_buffer(vk, w_bytes, usage, props, &buf[0], &mem[0], &map[0]) != 0) return -1;
    if (vk_alloc_buffer(vk, x_bytes, usage, props, &buf[1], &mem[1], &map[1]) != 0) return -1;
    if (vk_alloc_buffer(vk, y_bytes, usage, props, &buf[2], &mem[2], &map[2]) != 0) return -1;

    memcpy(map[0], w, w_bytes);
    memcpy(map[1], x, x_bytes);
    memset(map[2], 0, y_bytes);

    struct { uint32_t in_dim, out_dim; } pc = { in_dim, out_dim };
    uint32_t gx = (out_dim + 63u) / 64u;
    if (vk_kernel_dispatch(vk, k, buf, 3, &pc, sizeof(pc), gx, 1, 1) != 0) return -1;

    memcpy(out_y, map[2], y_bytes);

    for (int i = 0; i < 3; i++) {
        vkUnmapMemory(vk->device, mem[i]);
        vk_free_buffer(vk, buf[i], mem[i]);
    }
    return 0;
}

/* ─────────────────────────────────────────────────────────────────────── */

static void test_handcalc(VulkanCtx *vk, VulkanKernel *k) {
    fprintf(stderr, "── T1 hand-calc 4×2 ──\n");
    float w[2 * 4] = {
        1.0f, 0.0f, 0.0f, 0.0f,    /* row 0 */
        1.0f, 1.0f, 1.0f, 1.0f,    /* row 1 */
    };
    float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float y[2] = { 0 };
    if (run_matmul(vk, k, w, 4, x, 2, y) != 0) { failed++; return; }
    check_near(y[0],  1.0f, 1e-5f, "T1 out[0]=1");
    check_near(y[1], 10.0f, 1e-5f, "T1 out[1]=10");
}

static void test_identity_single_wg(VulkanCtx *vk, VulkanKernel *k) {
    fprintf(stderr, "── T2 identity-like 64×4096 (1 workgroup, 16 tile chunks) ──\n");
    const uint32_t in_dim  = 4096;
    const uint32_t out_dim = 64;
    float *w = calloc((size_t)out_dim * in_dim, sizeof(float));
    float *x = calloc((size_t)in_dim,          sizeof(float));
    float *y = calloc((size_t)out_dim,         sizeof(float));
    /* W[i, i] = 1.0 for i in [0, 64); zero elsewhere → out[i] = x[i] for i<64 */
    for (uint32_t i = 0; i < out_dim; i++) w[i * in_dim + i] = 1.0f;
    /* x[i] = (float)i for i<64, else 0 */
    for (uint32_t i = 0; i < 64; i++) x[i] = (float)i;

    if (run_matmul(vk, k, w, in_dim, x, out_dim, y) != 0) { failed++; goto done; }
    char name[32];
    for (uint32_t i = 0; i < out_dim; i++) {
        snprintf(name, sizeof(name), "T2 out[%u]", i);
        check_near(y[i], (float)i, 1e-5f, name);
    }
done:
    free(w); free(x); free(y);
}

static void test_identity_multi_wg(VulkanCtx *vk, VulkanKernel *k) {
    fprintf(stderr, "── T3 identity 128×128 (2 workgroups) ──\n");
    const uint32_t in_dim  = 128;
    const uint32_t out_dim = 128;
    float *w = calloc((size_t)out_dim * in_dim, sizeof(float));
    float *x = calloc((size_t)in_dim,          sizeof(float));
    float *y = calloc((size_t)out_dim,         sizeof(float));
    for (uint32_t i = 0; i < out_dim; i++) w[i * in_dim + i] = 1.0f;
    for (uint32_t i = 0; i < in_dim;  i++) x[i] = (float)(i * 2);     /* arbitrary */

    if (run_matmul(vk, k, w, in_dim, x, out_dim, y) != 0) { failed++; goto done; }
    char name[32];
    for (uint32_t i = 0; i < out_dim; i++) {
        snprintf(name, sizeof(name), "T3 out[%u]", i);
        check_near(y[i], (float)(i * 2), 1e-5f, name);
    }
done:
    free(w); free(x); free(y);
}

/* ─────────────────────────────────────────────────────────────────────── */

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1]
                                      : "../vulkan_infer/shaders/moe_matmul.spv";
    fprintf(stderr, "── test_moe_matmul_gpu ──\nshader: %s\n", spv_path);

    VulkanCtx vk;
    if (vk_ctx_init(&vk, 0) != 0) {
        fprintf(stderr, "SKIP: no Vulkan device available\n");
        return EXIT_SKIP;
    }

    VulkanKernel k;
    if (vk_kernel_load(&vk, spv_path, 3, 2 * sizeof(uint32_t),
                       "moe_matmul", &k) != 0) {
        vk_ctx_destroy(&vk);
        return 1;
    }

    test_handcalc(&vk, &k);
    test_identity_single_wg(&vk, &k);
    test_identity_multi_wg(&vk, &k);

    vk_kernel_destroy(&vk, &k);
    vk_ctx_destroy(&vk);

    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}

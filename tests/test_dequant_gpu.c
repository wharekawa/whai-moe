/*
 * test_dequant_gpu.c — exercises shaders/dequant_q4.comp on the actual GPU.
 *
 * Fixture (1 quantisation group of 64 elements):
 *   W: 8 × uint32 each = 0x76543210  (nibbles 0..7 low-to-high)
 *   S: scale[0]  = BF16 0.5  (0x3F00)
 *   B: bias[0]   = BF16 -1.0 (0xBF80)
 *
 * Expected output (8 repetitions, matches test_kernels.c hand-calc):
 *   [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, -1.0, -0.5, ..., 2.5]
 *
 * If vk_ctx_init fails (no Vulkan device — e.g. CI without GPU), the test
 * skips with exit code 77 (autotools convention).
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

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1]
                                      : "../vulkan_infer/shaders/dequant_q4.spv";

    fprintf(stderr, "── test_dequant_gpu ──\n");
    fprintf(stderr, "shader: %s\n", spv_path);

    VulkanCtx vk;
    if (vk_ctx_init(&vk, /*validation=*/0) != 0) {
        fprintf(stderr, "SKIP: no Vulkan device available\n");
        return EXIT_SKIP;
    }

    /* ── Build fixture data ── (uses whai_config.h::GROUP_SIZE = 64) */
    const int N_GROUPS = 1;
    const int N_PPG    = GROUP_SIZE / 8;            /* = 8 */
    const int N_ELEMS  = N_GROUPS * GROUP_SIZE;     /* = 64 */

    uint32_t W[8];                                   /* N_GROUPS * N_PPG = 8 */
    for (int i = 0; i < N_GROUPS * N_PPG; i++) W[i] = 0x76543210u;
    /* S/B: each holds 2 BF16 per uint32; we only need scale[0]/bias[0] so
     * one uint32 each is enough. Low-16 = group 0 value, high-16 unused. */
    uint32_t S[1] = { 0x3F00u };          /* BF16 0.5  in low 16 */
    uint32_t B[1] = { 0xBF80u };          /* BF16 -1.0 in low 16 */

    /* ── Allocate persistently-mapped host-coherent storage buffers ── */
    VkBuffer       buf[4];
    VkDeviceMemory mem[4];
    void          *map[4];

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                             | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                             | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (vk_alloc_buffer(&vk, sizeof(W), usage, props, &buf[0], &mem[0], &map[0]) != 0) goto fail;
    if (vk_alloc_buffer(&vk, sizeof(S), usage, props, &buf[1], &mem[1], &map[1]) != 0) goto fail;
    if (vk_alloc_buffer(&vk, sizeof(B), usage, props, &buf[2], &mem[2], &map[2]) != 0) goto fail;
    if (vk_alloc_buffer(&vk, (size_t)N_ELEMS * sizeof(float),
                        usage, props, &buf[3], &mem[3], &map[3]) != 0) goto fail;

    memcpy(map[0], W, sizeof(W));
    memcpy(map[1], S, sizeof(S));
    memcpy(map[2], B, sizeof(B));
    memset(map[3], 0, (size_t)N_ELEMS * sizeof(float));

    /* ── Load shader + dispatch ── */
    VulkanKernel k;
    if (vk_kernel_load(&vk, spv_path, /*bindings=*/4,
                       /*pc_size=*/7 * sizeof(uint32_t),
                       "dequant_q4", &k) != 0) goto fail;

    struct {
        uint32_t num_groups, group_size, packed_per_group;
        uint32_t w_start, s_start, b_start, out_start;
    } pc = {
        .num_groups       = (uint32_t)N_GROUPS,
        .group_size       = (uint32_t)GROUP_SIZE,
        .packed_per_group = (uint32_t)N_PPG,
        .w_start = 0, .s_start = 0, .b_start = 0, .out_start = 0,
    };
    if (vk_kernel_dispatch(&vk, &k, buf, 4, &pc, sizeof(pc),
                           (uint32_t)N_GROUPS, 1, 1) != 0) goto fail;

    /* ── Verify ── */
    float *out = (float *)map[3];
    float expect_pattern[8] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f };
    char name[32];
    for (int i = 0; i < N_ELEMS; i++) {
        snprintf(name, sizeof(name), "out[%d]", i);
        check_near(out[i], expect_pattern[i & 7], 1e-3f, name);
    }

    /* ── Cleanup ── */
    vk_kernel_destroy(&vk, &k);
    for (int i = 0; i < 4; i++) {
        vkUnmapMemory(vk.device, mem[i]);
        vk_free_buffer(&vk, buf[i], mem[i]);
    }
    vk_ctx_destroy(&vk);

    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;

fail:
    vk_ctx_destroy(&vk);
    fprintf(stderr, "test_dequant_gpu: setup error\n");
    return 1;
}

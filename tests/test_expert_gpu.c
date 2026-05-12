/*
 * test_expert_gpu.c — full SSD→staging→dequant→3-matmul+silu_mul pipeline.
 *
 * Synthetic expert (all-zero quantised nibbles):
 *   - all W bytes = 0          (every nibble = 0)
 *   - all scales  = 0x3F80    (BF16 1.0)
 *   - all biases  = 0x0000    (BF16 0.0)
 *  → dequant: 0 * 1.0 + 0.0 = 0  for every weight element
 *  → every matmul output = 0
 *  → silu(0)*0 = 0
 *  → final hidden_out = [0, 0, ..., 0] × 4096
 *
 * Exercises all 7 GPU dispatches end-to-end:
 *   3× dequant_q4 (gate/up/down) + 2× matmul (gate/up) + silu_mul + 1× matmul (down)
 *
 * Skips with exit 77 if no Vulkan device.
 */

#define _GNU_SOURCE
#include "expert_forward.h"
#include "vk_kernel.h"
#include "vulkan_ctx.h"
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

/* Fill one half of the expert layout (gate / up / down) with the all-zero
 * fixture: weights packed as 0, scales BF16=1.0, biases BF16=0.0. */
static void fill_zero_section(uint8_t *base,
                              size_t w_off, size_t w_bytes,
                              size_t s_off, size_t s_bytes,
                              size_t b_off, size_t b_bytes) {
    memset(base + w_off, 0, w_bytes);            /* nibbles = 0 */
    uint16_t *scales = (uint16_t *)(base + s_off);
    for (size_t i = 0; i < s_bytes / 2; i++) scales[i] = 0x3F80u;  /* 1.0 */
    memset(base + b_off, 0, b_bytes);            /* 0.0 */
}

int main(int argc, char **argv) {
    const char *shader_dir = (argc > 1) ? argv[1] : "../vulkan_infer/shaders";
    fprintf(stderr, "── test_expert_gpu ──\nshaders: %s\n", shader_dir);

    VulkanCtx vk;
    if (vk_ctx_init(&vk, 0) != 0) {
        fprintf(stderr, "SKIP: no Vulkan device available\n");
        return EXIT_SKIP;
    }

    ExpertKernels kernels;
    ExpertScratch scratch;
    if (expert_kernels_load(&vk, shader_dir, &kernels) != 0) { vk_ctx_destroy(&vk); return 1; }
    if (expert_scratch_init(&vk, &scratch) != 0)              { vk_ctx_destroy(&vk); return 1; }

    /* ── Build all-zero synthetic expert (7 MB) ── */
    uint8_t *expert_data = calloc(1, EXPERT_SIZE);
    fill_zero_section(expert_data, GATE_W_OFF, 2097152, GATE_S_OFF, 131072, GATE_B_OFF, 131072);
    fill_zero_section(expert_data, UP_W_OFF,   2097152, UP_S_OFF,   131072, UP_B_OFF,   131072);
    fill_zero_section(expert_data, DOWN_W_OFF, 2097152, DOWN_S_OFF, 131072, DOWN_B_OFF, 131072);

    /* ── Allocate host-coherent buffers for expert, hidden_in, hidden_out ── */
    VkBuffer       buf_expert, buf_in, buf_out;
    VkDeviceMemory mem_expert, mem_in, mem_out;
    void          *map_expert, *map_in, *map_out;
    VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                         | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                         | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags P = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    if (vk_alloc_buffer(&vk, EXPERT_SIZE,            U, P, &buf_expert, &mem_expert, &map_expert) != 0) goto fail;
    if (vk_alloc_buffer(&vk, HIDDEN_DIM*sizeof(float), U, P, &buf_in,  &mem_in,  &map_in)  != 0) goto fail;
    if (vk_alloc_buffer(&vk, HIDDEN_DIM*sizeof(float), U, P, &buf_out, &mem_out, &map_out) != 0) goto fail;

    memcpy(map_expert, expert_data, EXPERT_SIZE);
    /* hidden_in = arbitrary non-zero vector */
    float *hin = (float *)map_in;
    for (int i = 0; i < HIDDEN_DIM; i++) hin[i] = 1.0f + (float)i * 0.001f;
    memset(map_out, 0xCC, HIDDEN_DIM * sizeof(float));   /* poison */

    /* ── Run the full pipeline ── */
    fprintf(stderr, "Running fused_expert_forward()...\n");
    double t0 = now_ms();
    int rc = fused_expert_forward(&vk, &kernels, &scratch, buf_expert, buf_in, buf_out);
    double t1 = now_ms();
    if (rc != 0) {
        fprintf(stderr, "fused_expert_forward returned %d\n", rc);
        failed++;
        goto cleanup;
    }
    fprintf(stderr, "fused_expert_forward: %.0f ms\n", t1 - t0);

    /* ── Verify hidden_out is all zeros (and not NaN) ── */
    float *hout = (float *)map_out;
    int n_zero = 0, n_nan = 0;
    float max_abs = 0.0f;
    for (int i = 0; i < HIDDEN_DIM; i++) {
        if (isnan(hout[i])) { n_nan++; }
        else {
            float a = fabsf(hout[i]);
            if (a > max_abs) max_abs = a;
            if (a < 1e-5f) n_zero++;
        }
    }
    fprintf(stderr, "n_zero=%d  n_nan=%d  max|out|=%.2e\n", n_zero, n_nan, max_abs);
    if (n_nan == 0)            passed++; else { failed++; fprintf(stderr, "FAIL: NaN in output\n"); }
    if (n_zero == HIDDEN_DIM)  passed++; else { failed++; fprintf(stderr, "FAIL: not all zero (n_zero=%d)\n", n_zero); }
    if (max_abs < 1e-5f)       passed++; else { failed++; fprintf(stderr, "FAIL: max|out| too large\n"); }

cleanup:
    vkUnmapMemory(vk.device, mem_expert);
    vkUnmapMemory(vk.device, mem_in);
    vkUnmapMemory(vk.device, mem_out);
    vk_free_buffer(&vk, buf_expert, mem_expert);
    vk_free_buffer(&vk, buf_in,  mem_in);
    vk_free_buffer(&vk, buf_out, mem_out);
    free(expert_data);
    expert_scratch_destroy(&vk, &scratch);
    expert_kernels_destroy(&vk, &kernels);
    vk_ctx_destroy(&vk);

    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;

fail:
    fprintf(stderr, "test_expert_gpu: setup error before pipeline ran\n");
    free(expert_data);
    expert_scratch_destroy(&vk, &scratch);
    expert_kernels_destroy(&vk, &kernels);
    vk_ctx_destroy(&vk);
    return 1;
}

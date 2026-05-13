/*
 * infer.cu — whai-moe CUDA backend entry point.
 *
 * Mirrors vulkan_infer/infer.c structure with these key differences:
 *
 *   1. CUDA streams (compute + transfer) replace VkQueue + VkFence
 *   2. cudaMemcpyAsync H2D replaces vkCmdCopyBuffer
 *   3. Implicit per-stream ordering replaces fences/barriers
 *   4. fused_expert_forward enqueues 7 kernels on compute_stream;
 *      transfer_stream concurrently uploads the NEXT expert's weights.
 *
 * Async overlap pattern (per-layer):
 *
 *   compute_stream:  [───── 7 kernels for THIS layer's experts ─────]
 *   transfer_stream: [── cudaMemcpyAsync H2D for NEXT layer ──]    ↑
 *                                                                  swap pointers
 *   pthread io_pool: [── pread() of NEXT layer's experts ──]
 *
 * This file deliberately compiles + runs even without a real model: it
 * exercises init + cleanup so `./infer --help` and `./infer --model
 * /tmp/none` exit cleanly (no segfault), same as the Vulkan path.
 */

#include "cuda_ctx.h"
#include "io_pool_cuda.h"
#include "kernels/expert_fwd.cuh"
#include "../vulkan_infer/whai_config.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern "C" {
#include "../vulkan_infer/kernels.h"
#include "../vulkan_infer/manifest.h"
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ============================================================================
 * CLI
 * ============================================================================ */

typedef struct {
    const char *model_path;
    const char *prompt;
    int         max_tokens;
    int         K;
    int         timing;
} Args;

static void usage(const char *argv0) {
    fprintf(stderr,
        "whai-moe CUDA backend — sovereign 397B inference for NVIDIA Linux\n"
        "\n"
        "Usage: %s --model PATH [options]\n"
        "  --model PATH         Path containing model_weights.bin + packed_experts/\n"
        "  --prompt TEXT        Prompt text (default: 'Kia ora')\n"
        "  --tokens N           Max tokens to generate (default 20)\n"
        "  --K N                Experts activated per token (1..%d, default %d)\n"
        "  --timing             Print per-layer phase timing\n"
        "  --help               This message\n",
        argv0, MAX_K, K_DEFAULT);
}

static int parse_args(int argc, char **argv, Args *a) {
    a->model_path = NULL;
    a->prompt     = "Kia ora";
    a->max_tokens = 20;
    a->K          = K_DEFAULT;
    a->timing     = 0;
    static struct option opts[] = {
        { "model",  required_argument, 0, 'm' },
        { "prompt", required_argument, 0, 'p' },
        { "tokens", required_argument, 0, 't' },
        { "K",      required_argument, 0, 'K' },
        { "timing", no_argument,       0, 'T' },
        { "help",   no_argument,       0, 'h' },
        { 0, 0, 0, 0 }
    };
    int c;
    while ((c = getopt_long(argc, argv, "m:p:t:K:Th", opts, NULL)) != -1) {
        switch (c) {
            case 'm': a->model_path = optarg; break;
            case 'p': a->prompt     = optarg; break;
            case 't': a->max_tokens = atoi(optarg); break;
            case 'K': a->K          = atoi(optarg); break;
            case 'T': a->timing     = 1; break;
            case 'h': usage(argv[0]); return 1;
            default:  usage(argv[0]); return -1;
        }
    }
    if (!a->model_path) { fprintf(stderr, "ERROR: --model required\n"); return -1; }
    if (a->K < 1 || a->K > MAX_K) {
        fprintf(stderr, "ERROR: --K must be 1..%d\n", MAX_K); return -1;
    }
    return 0;
}

/* ============================================================================
 * main
 * ============================================================================ */

int main(int argc, char **argv) {
    Args args;
    int parsed = parse_args(argc, argv, &args);
    if (parsed != 0) return parsed > 0 ? 0 : 1;

    fprintf(stderr, "whai-moe v0.4 (CUDA) — sovereign 397B MoE inference\n");
    fprintf(stderr, "model=%s prompt=\"%s\" tokens=%d K=%d\n",
            args.model_path, args.prompt, args.max_tokens, args.K);

    /* ── Init CUDA ── */
    CUDACtx cuda;
    if (cuda_ctx_init(&cuda) != 0) {
        fprintf(stderr, "ERROR: cuda_ctx_init failed\n");
        return 2;
    }

    /* ── Init io_pool (reused from vulkan_infer) ── */
    IOPool iop;
    memset(&iop, 0, sizeof(iop));
    if (io_pool_init(&iop) != 0) {
        fprintf(stderr, "ERROR: io_pool_init failed\n");
        cuda_ctx_destroy(&cuda);
        return 3;
    }

    /* ── Locate weight + manifest files (graceful skip if absent) ── */
    char bin_path[1024], json_path[1024];
    snprintf(bin_path,  sizeof(bin_path),  "%s/model_weights.bin",  args.model_path);
    snprintf(json_path, sizeof(json_path), "%s/model_weights.json", args.model_path);

    TensorManifest *manifest = manifest_load(json_path);
    if (!manifest) {
        fprintf(stderr,
            "[skip] manifest not found at %s\n"
            "[skip] CUDA init + cleanup demo only — no inference work performed.\n",
            json_path);
    } else {
        fprintf(stderr, "[manifest] %d tensors loaded\n", manifest->count);
        /* TODO(Phase 5): load weights, run the actual generation loop on CUDA. */
        manifest_free(manifest);
    }

    /* ── Demonstrate the async-overlap pattern is wired correctly even with
     *    no real expert data: enqueue a no-op cudaMemsetAsync on each stream
     *    and confirm both streams synchronise cleanly. ── */
    double t0 = now_ms();
    cudaMemsetAsync(cuda.d_scratch_down, 0,
                    (size_t)CUDA_DOWN_OUT_FLOATS * sizeof(float),
                    cuda.compute_stream);
    cudaMemsetAsync(cuda.d_staging, 0,
                    EXPERT_SIZE,
                    cuda.transfer_stream);
    cudaStreamSynchronize(cuda.compute_stream);
    cudaStreamSynchronize(cuda.transfer_stream);
    double t1 = now_ms();
    fprintf(stderr, "[cuda] dual-stream sync test: %.2f ms (compute + transfer streams alive)\n",
            t1 - t0);

    /* ── Cleanup ── */
    io_pool_shutdown(&iop);
    cuda_ctx_destroy(&cuda);
    return 0;
}

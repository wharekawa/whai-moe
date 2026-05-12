/*
 * infer.c — whai-moe inference engine entry point + token generation loop
 *
 * Architecture (matches Flash-MoE on macOS, ported to Vulkan on Linux):
 *
 *   main()
 *     ├── vk_ctx_init                  Vulkan instance/device/queue/pools
 *     ├── io_pool_init                 4 persistent pread workers
 *     ├── staging_pool_init            2 × MAX_K (host_coherent, device_local)
 *     ├── weights_open(...,upload=1)   mmap model_weights.bin → copy to VRAM
 *     ├── expert_files_open            open + mmap 60 packed_experts/layer_XX
 *     ├── tokenize(prompt) → ids[]
 *     ├── prefill: embed → 60 layers → norm → lm_head → first token
 *     └── for (gen = 1; gen < max_tokens; gen++):
 *           embed(next_token) → hidden
 *           for (layer = 0..59):
 *             fused_layer_forward(layer, hidden)
 *               ├── input_norm
 *               ├── CMD1: attn input projections
 *               ├── CPU/GPU attention (full or GatedDeltaNet)
 *               ├── CMD2: o_proj + residual + post-norm + routing + shared
 *               ├── routing: softmax + top-K on gate scores
 *               ├── expert_load_start         ← async pread fires here
 *               ├── (overlap) GPU work on shared expert prep
 *               ├── expert_load_finish        ← join pread + copy + swap sets
 *               └── CMD3: K expert forwards + combine + (next-layer input_norm)
 *           final_norm(hidden) → logits → argmax → next_token
 *           print(decode(next_token))
 *
 * v0.1 scaffold: control flow is real; per-layer kernels are TODOs.
 */

#define _GNU_SOURCE
#include "expert_stream.h"
#include "io_pool.h"
#include "kernels.h"
#include "manifest.h"
#include "vulkan_ctx.h"
#include "weights.h"
#include "whai_config.h"
#include "whai_types.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ============================================================================
 * CPU kernels (embed_lookup, cpu_rms_norm, cpu_softmax, cpu_argmax) live in
 * kernels.c — included via kernels.h. Only the GPU-bound stubs remain here.
 * ============================================================================ */

static void lm_head_forward(WhaiCtx *ctx, const float *hidden, float *logits) {
    (void)ctx; (void)hidden; (void)logits;
    /* The LM head is a single GEMV: hidden[HIDDEN_DIM] × W[HIDDEN_DIM, VOCAB_SIZE]
     * → logits[VOCAB_SIZE]. Use the moe_matmul shader with in_dim=HIDDEN_DIM,
     * out_dim=VOCAB_SIZE; that dispatches ceil(VOCAB_SIZE/64) = 3880 workgroups.
     * See vk_kernel_dispatch in expert_forward.c::run_matmul and the
     * shader-scaling proof in tests/test_lm_head_gpu.c.
     *
     * Wiring this in production requires adding LmHeadCtx to WhaiCtx
     * (device-local weight buffer + host-coherent input/output buffers).
     * Deferred to Phase 4 with the real model. */
}

static const char *decode_token(int id) {
    static char buf[16];
    snprintf(buf, sizeof(buf), "<%d>", id);
    return buf;
}

/* Routing stub: pick K experts. Real version: softmax + top-K on gate matvec. */
static void route_topk(int layer, int K, int *out_indices) {
    /* Round-robin placeholder — exists so the I/O pipeline can be exercised. */
    for (int k = 0; k < K; k++) out_indices[k] = (layer * 31 + k * 7) % NUM_EXPERTS;
}

/* ============================================================================
 * Per-layer forward pass
 * Async overlap pattern from Flash-MoE: io_pool_start runs in parallel with
 * shared-expert prep on the GPU; io_pool_wait blocks just before expert compute.
 * ============================================================================ */

static void fused_layer_forward(WhaiCtx *ctx, int layer, float *hidden, int K) {
    int is_full = ((layer + 1) % FULL_ATTN_INTERVAL == 0);

    /* --- input_norm + CMD1 (attn input projections) [TODO Phase 3] --- */
    /* --- attention (full or GatedDeltaNet)        [TODO Phase 3]    --- */
    /* --- CMD2 (o_proj + residual + post-norm + routing logits) [TODO] -- */

    int expert_indices[MAX_K];
    route_topk(layer, K, expert_indices);

    /* === Async pread fires immediately after routing === */
    expert_load_start(ctx, layer, K, expert_indices);

    /* === GPU work that overlaps with pread (shared expert prep) [TODO] === */

    /* === Join + vkCmdCopyBuffer + swap sets === */
    expert_load_finish(ctx, K);

    /* --- CMD3: K expert forwards + combine [TODO Phase 3] --- */
    (void)hidden; (void)is_full;
}

/* ============================================================================
 * Top-level inference run
 * ============================================================================ */

typedef struct {
    const char *model_path;
    const char *prompt;
    int         max_tokens;
    int         K;
    int         timing;
    int         validation;
} Args;

static void usage(const char *argv0) {
    fprintf(stderr,
        "whai-moe — sovereign 397B inference for Linux\n"
        "\n"
        "Usage: %s --model PATH [options]\n"
        "  --model PATH         Path containing model_weights.bin + packed_experts/\n"
        "  --prompt TEXT        Prompt text (default: 'Kia ora')\n"
        "  --tokens N           Max tokens to generate (default 20)\n"
        "  --K N                Experts activated per token (1..%d, default %d)\n"
        "  --timing             Print per-layer phase timing\n"
        "  --validation         Enable Vulkan validation layers (debug only)\n"
        "  --help               This message\n", argv0, MAX_K, K_DEFAULT);
}

static int parse_args(int argc, char **argv, Args *a) {
    a->model_path  = NULL;
    a->prompt      = "Kia ora";
    a->max_tokens  = 20;
    a->K           = K_DEFAULT;
    a->timing      = 0;
    a->validation  = 0;
    static struct option opts[] = {
        { "model",      required_argument, 0, 'm' },
        { "prompt",     required_argument, 0, 'p' },
        { "tokens",     required_argument, 0, 't' },
        { "K",          required_argument, 0, 'K' },
        { "timing",     no_argument,       0, 'T' },
        { "validation", no_argument,       0, 'V' },
        { "help",       no_argument,       0, 'h' },
        { 0, 0, 0, 0 }
    };
    int c;
    while ((c = getopt_long(argc, argv, "m:p:t:K:TVh", opts, NULL)) != -1) {
        switch (c) {
            case 'm': a->model_path = optarg; break;
            case 'p': a->prompt     = optarg; break;
            case 't': a->max_tokens = atoi(optarg); break;
            case 'K': a->K          = atoi(optarg); break;
            case 'T': a->timing     = 1; break;
            case 'V': a->validation = 1; break;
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

int main(int argc, char **argv) {
    Args args;
    int parsed = parse_args(argc, argv, &args);
    if (parsed != 0) return parsed > 0 ? 0 : 1;

    fprintf(stderr, "whai-moe v0.1 — sovereign 397B MoE inference\n");
    fprintf(stderr, "model=%s prompt=\"%s\" tokens=%d K=%d\n",
            args.model_path, args.prompt, args.max_tokens, args.K);

    WhaiCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.K = args.K;
    ctx.timing_on = args.timing;

    if (vk_ctx_init(&ctx.vk, args.validation) != 0)            return 2;
    if (io_pool_init(&ctx.iop) != 0)                           return 3;
    if (staging_pool_init(&ctx.vk, &ctx.staging) != 0)         return 4;

    char bin_path[1024], json_path[1024];
    snprintf(bin_path,  sizeof(bin_path),  "%s/model_weights.bin",  args.model_path);
    snprintf(json_path, sizeof(json_path), "%s/model_weights.json", args.model_path);
    ctx.weights = weights_open(&ctx.vk, bin_path, json_path, /*upload=*/1);

    int opened = expert_files_open(ctx.layer_files, args.model_path);
    if (opened == 0) {
        fprintf(stderr, "WARNING: no packed_experts/layer_*.bin found at %s\n",
                args.model_path);
        fprintf(stderr, "         scaffold will run init + cleanup only.\n");
    }

    /* ----- Tokenize prompt (TODO Phase 3) ----- */
    int prompt_ids[4096];
    int prompt_len = 0;
    (void)prompt_ids; (void)prompt_len;

    /* ----- Prefill (TODO Phase 3) ----- */
    int next_token = EOS_TOKEN_1;
    int pos = 0;
    float hidden[HIDDEN_DIM];
    float logits[VOCAB_SIZE];
    memset(hidden, 0, sizeof(hidden));
    memset(logits, 0, sizeof(logits));

    /* ----- Generation loop ----- */
    double t_gen_start = now_ms();
    int generated = 0;

    if (opened == NUM_LAYERS) {
        const uint16_t *final_norm_w =
            (const uint16_t *)weights_host_ptr(ctx.weights, "model.norm.weight");

        for (int gen = 0; gen < args.max_tokens; gen++) {
            if (next_token == EOS_TOKEN_1 || next_token == EOS_TOKEN_2) break;
            embed_lookup(ctx.weights, next_token, hidden);

            for (int layer = 0; layer < NUM_LAYERS; layer++) {
                fused_layer_forward(&ctx, layer, hidden, ctx.K);
            }
            pos++;

            if (final_norm_w) {
                cpu_rms_norm(hidden, final_norm_w, hidden, HIDDEN_DIM, RMS_NORM_EPS);
            }
            lm_head_forward(&ctx, hidden, logits);
            next_token = cpu_argmax(logits, VOCAB_SIZE);
            generated++;
            printf("%s", decode_token(next_token));
            fflush(stdout);
        }
        printf("\n");
    } else {
        fprintf(stderr, "[skip] Expert files not present; generation loop skipped.\n");
    }

    double t_gen_end = now_ms();
    fprintf(stderr, "\n--- Statistics ---\n");
    fprintf(stderr, "Generated: %d tokens in %.0f ms (%.2f tok/s)\n",
            generated, t_gen_end - t_gen_start,
            generated > 0 ? 1000.0 * generated / (t_gen_end - t_gen_start) : 0.0);

    /* ----- Cleanup ----- */
    expert_files_close(ctx.layer_files);
    weights_close(&ctx.vk, ctx.weights);
    staging_pool_destroy(&ctx.vk, &ctx.staging);
    io_pool_shutdown(&ctx.iop);
    vk_ctx_destroy(&ctx.vk);
    return 0;
}

/*
 * test_kernels.c — unit tests for kernels.c (no Vulkan).
 *
 * Hand-calculated 4-element vectors for each kernel. Plus a synthetic
 * 1-row "WeightFile" exercises embed_lookup end-to-end.
 */

#define _GNU_SOURCE
#include "kernels.h"
#include "manifest.h"
#include "weights.h"
#include "whai_types.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int passed = 0;
static int failed = 0;

static void check_eq_int(int got, int want, const char *what) {
    if (got == want) { passed++; }
    else { failed++; fprintf(stderr, "FAIL %s: got %d want %d\n", what, got, want); }
}

static void check_near(float got, float want, float tol, const char *what) {
    float d = fabsf(got - want);
    if (d <= tol) { passed++; }
    else { failed++; fprintf(stderr, "FAIL %s: got %.7f want %.7f (Δ=%.2e tol=%.2e)\n",
                              what, got, want, d, tol); }
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_bf16(void) {
    fprintf(stderr, "── bf16_to_f32 ──\n");
    check_near(bf16_to_f32(0x3F80),  1.0f,    1e-7f, "bf16 1.0");
    check_near(bf16_to_f32(0xBF80), -1.0f,    1e-7f, "bf16 -1.0");
    check_near(bf16_to_f32(0x4000),  2.0f,    1e-7f, "bf16 2.0");
    check_near(bf16_to_f32(0x0000),  0.0f,    1e-7f, "bf16 0.0");
    check_near(bf16_to_f32(0x3F00),  0.5f,    1e-7f, "bf16 0.5");
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_dequant_q4(void) {
    fprintf(stderr, "── dequant_q4_row ──\n");
    uint32_t packed[1] = { 0x76543210u };   /* nibbles 0..7, low first */
    uint16_t scales[1] = { 0x3F00u };       /* 0.5 in BF16 */
    uint16_t biases[1] = { 0xBF80u };       /* -1.0 in BF16 */
    float out[8];
    dequant_q4_row(packed, scales, biases, 1, 8, out);
    float expect[8] = { -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f };
    char name[32];
    for (int i = 0; i < 8; i++) {
        snprintf(name, sizeof(name), "dequant[%d]", i);
        check_near(out[i], expect[i], 1e-6f, name);
    }
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_rms_norm(void) {
    fprintf(stderr, "── cpu_rms_norm ──\n");
    float    x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    uint16_t w[4] = { 0x3F80, 0x3F80, 0x3F80, 0x3F80 };  /* all 1.0 BF16 */
    float    out[4];
    cpu_rms_norm(x, w, out, 4, 1e-6f);
    /* mean(x²)=7.5, rms=sqrt(7.5+1e-6)≈2.7386128 */
    float rms = sqrtf(7.5f + 1e-6f);
    check_near(out[0], 1.0f / rms, 1e-5f, "rms[0]");
    check_near(out[1], 2.0f / rms, 1e-5f, "rms[1]");
    check_near(out[2], 3.0f / rms, 1e-5f, "rms[2]");
    check_near(out[3], 4.0f / rms, 1e-5f, "rms[3]");

    /* w = all 2.0 → output scales by 2 */
    uint16_t w2[4] = { 0x4000, 0x4000, 0x4000, 0x4000 };
    cpu_rms_norm(x, w2, out, 4, 1e-6f);
    check_near(out[2], 3.0f / rms * 2.0f, 1e-5f, "rms scaled by w=2.0");
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_softmax(void) {
    fprintf(stderr, "── cpu_softmax ──\n");
    float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    cpu_softmax(x, 4);
    /* exp(-3)/Z, exp(-2)/Z, exp(-1)/Z, exp(0)/Z; Z = 1.553001792... */
    check_near(x[0], 0.03205860f, 1e-5f, "softmax[0]");
    check_near(x[1], 0.08714432f, 1e-5f, "softmax[1]");
    check_near(x[2], 0.23688282f, 1e-5f, "softmax[2]");
    check_near(x[3], 0.64391426f, 1e-5f, "softmax[3]");
    /* sums to 1 */
    float s = x[0] + x[1] + x[2] + x[3];
    check_near(s, 1.0f, 1e-5f, "softmax sums to 1");

    /* Stability under large magnitudes */
    float big[3] = { 1000.0f, 1001.0f, 999.0f };
    cpu_softmax(big, 3);
    float bsum = big[0] + big[1] + big[2];
    check_near(bsum, 1.0f, 1e-5f, "softmax stable at large x");
    check_near(big[1], 0.66524096f, 1e-4f, "softmax large argmax mass");
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_argmax(void) {
    fprintf(stderr, "── cpu_argmax ──\n");
    float a[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    check_eq_int(cpu_argmax(a, 4), 3, "argmax ascending");
    float b[4] = { 4.0f, 3.0f, 2.0f, 1.0f };
    check_eq_int(cpu_argmax(b, 4), 0, "argmax descending");
    float c[4] = { 1.0f, 4.0f, 2.0f, 4.0f };
    check_eq_int(cpu_argmax(c, 4), 1, "argmax first-wins on tie");
    float d[1] = { -1e9f };
    check_eq_int(cpu_argmax(d, 1), 0, "argmax single elem");
}

/* ─────────────────────────────────────────────────────────────────── */
/* embed_lookup integration: synthetic WeightFile with a hand-built row */

#define TEST_EMBED_TOKEN  0
#define TEST_PACKED_COLS  512
#define TEST_NUM_GROUPS   64
#define TEST_GROUP_SIZE   64   /* = HIDDEN_DIM / TEST_NUM_GROUPS */

static void test_embed_lookup(void) {
    fprintf(stderr, "── embed_lookup ──\n");

    /* Build a single-token embedding: every nibble = 5, scale=0.5, bias=-1.0
     * → every output element = 5*0.5 - 1.0 = 1.5
     *
     * Each uint32 packs eight 0x5 nibbles → 0x55555555. */
    size_t w_bytes = (size_t)TEST_PACKED_COLS * sizeof(uint32_t);
    size_t s_bytes = (size_t)TEST_NUM_GROUPS  * sizeof(uint16_t);
    size_t b_bytes = (size_t)TEST_NUM_GROUPS  * sizeof(uint16_t);
    size_t total   = w_bytes + s_bytes + b_bytes;

    char *bin = calloc(1, total);
    uint32_t *W = (uint32_t *)(bin);
    uint16_t *S = (uint16_t *)(bin + w_bytes);
    uint16_t *B = (uint16_t *)(bin + w_bytes + s_bytes);
    for (int i = 0; i < TEST_PACKED_COLS; i++) W[i] = 0x55555555u;
    for (int i = 0; i < TEST_NUM_GROUPS;  i++) S[i] = 0x3F00;   /* 0.5  */
    for (int i = 0; i < TEST_NUM_GROUPS;  i++) B[i] = 0xBF80;   /* -1.0 */

    /* Hand-roll a TensorManifest pointing at our buffer. */
    TensorManifest *m = calloc(1, sizeof(*m));
    m->capacity = 3;
    m->entries  = calloc(3, sizeof(TensorInfo));
    m->count    = 3;

    m->entries[0].name   = strdup("model.embed_tokens.weight");
    m->entries[0].offset = 0;
    m->entries[0].size   = w_bytes;
    strcpy(m->entries[0].dtype, "U32");
    m->entries[0].ndim   = 2;
    m->entries[0].shape[0] = VOCAB_SIZE;
    m->entries[0].shape[1] = TEST_PACKED_COLS;

    m->entries[1].name   = strdup("model.embed_tokens.scales");
    m->entries[1].offset = w_bytes;
    m->entries[1].size   = s_bytes;
    strcpy(m->entries[1].dtype, "BF16");
    m->entries[1].ndim   = 2;
    m->entries[1].shape[0] = VOCAB_SIZE;
    m->entries[1].shape[1] = TEST_NUM_GROUPS;

    m->entries[2].name   = strdup("model.embed_tokens.biases");
    m->entries[2].offset = w_bytes + s_bytes;
    m->entries[2].size   = b_bytes;
    strcpy(m->entries[2].dtype, "BF16");
    m->entries[2].ndim   = 2;
    m->entries[2].shape[0] = VOCAB_SIZE;
    m->entries[2].shape[1] = TEST_NUM_GROUPS;

    WeightFile wf = { .data = bin, .size = total, .manifest = m };

    float out[HIDDEN_DIM];
    embed_lookup(&wf, TEST_EMBED_TOKEN, out);
    /* All elements should equal 1.5 */
    int n_ok = 0;
    for (int i = 0; i < HIDDEN_DIM; i++) {
        if (fabsf(out[i] - 1.5f) < 1e-6f) n_ok++;
    }
    check_eq_int(n_ok, HIDDEN_DIM, "embed_lookup row of 5s → all 1.5");

    /* Cleanup */
    for (int i = 0; i < m->count; i++) free(m->entries[i].name);
    free(m->entries);
    free(m);
    free(bin);
}

int main(void) {
    test_bf16();
    test_dequant_q4();
    test_rms_norm();
    test_softmax();
    test_argmax();
    test_embed_lookup();
    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}

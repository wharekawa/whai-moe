/*
 * test_full_attn.c — unit tests for full multi-head attention primitives.
 *
 * All fixtures use theta=1 (instead of 10M) so RoPE rotations are visible
 * to the unit test eye. The production code uses ROPE_THETA from whai_config.h
 * but the primitive is parametric.
 */

#define _GNU_SOURCE
#include "kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int passed = 0;
static int failed = 0;

static void check_near(float got, float want, float tol, const char *what) {
    if (fabsf(got - want) <= tol) { passed++; }
    else { failed++; fprintf(stderr, "FAIL %s: got %.7f want %.7f Δ=%.2e\n",
                              what, got, want, fabsf(got - want)); }
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_rope_basic(void) {
    fprintf(stderr, "── RoPE basic (head_dim=2, rotary_dim=2, theta=1, pos=1) ──\n");
    /* one head, head_dim=2, rotary_dim=2, theta=1, pos=1
     *   half=1, i=0, freq=1, angle=1
     *   cos(1)≈0.5403023, sin(1)≈0.8414710
     *   new q[0] = 1*cos − 0*sin = cos(1)
     *   new q[1] = 1*sin + 0*cos = sin(1)  */
    float q[2] = { 1.0f, 0.0f };
    float k[2] = { 1.0f, 0.0f };
    cpu_apply_rotary_emb(q, k, /*pos=*/1, 1, 1, /*head_dim=*/2, /*rotary_dim=*/2, /*theta=*/1.0f);
    check_near(q[0],  cosf(1.0f), 1e-6f, "rope_basic q[0]=cos(1)");
    check_near(q[1],  sinf(1.0f), 1e-6f, "rope_basic q[1]=sin(1)");
    check_near(k[0],  cosf(1.0f), 1e-6f, "rope_basic k[0]=cos(1)");
    check_near(k[1],  sinf(1.0f), 1e-6f, "rope_basic k[1]=sin(1)");
}

static void test_rope_partial(void) {
    fprintf(stderr, "── RoPE partial (head_dim=4, rotary_dim=2 — only first 2 dims rotated) ──\n");
    float q[4] = { 1.0f, 0.0f, 5.0f, 7.0f };
    float k[4] = { 0.0f, 1.0f, 9.0f, 11.0f };
    cpu_apply_rotary_emb(q, k, /*pos=*/1, 1, 1, /*head_dim=*/4, /*rotary_dim=*/2, /*theta=*/1.0f);
    check_near(q[0],  cosf(1.0f), 1e-6f, "rope_partial q[0] rotated");
    check_near(q[1],  sinf(1.0f), 1e-6f, "rope_partial q[1] rotated");
    check_near(q[2],  5.0f,       1e-7f, "rope_partial q[2] preserved");
    check_near(q[3],  7.0f,       1e-7f, "rope_partial q[3] preserved");
    /* k: pairs (k[0]=0, k[1]=1), new k[0] = 0*cos − 1*sin = −sin(1)
                                 new k[1] = 0*sin + 1*cos =  cos(1) */
    check_near(k[0], -sinf(1.0f), 1e-6f, "rope_partial k[0]");
    check_near(k[1],  cosf(1.0f), 1e-6f, "rope_partial k[1]");
    check_near(k[2],  9.0f,       1e-7f, "rope_partial k[2] preserved");
    check_near(k[3], 11.0f,       1e-7f, "rope_partial k[3] preserved");
}

static void test_rope_multihead(void) {
    fprintf(stderr, "── RoPE multi-head (num_heads=2, num_kv_heads=1) ──\n");
    float q[4] = { 1.0f, 0.0f, 0.0f, 1.0f };   /* head 0 = [1,0], head 1 = [0,1] */
    float k[2] = { 1.0f, 1.0f };
    cpu_apply_rotary_emb(q, k, /*pos=*/1, 2, 1, /*head_dim=*/2, /*rotary_dim=*/2, /*theta=*/1.0f);
    check_near(q[0],  cosf(1.0f), 1e-6f, "rope_mh q_head0[0]");
    check_near(q[1],  sinf(1.0f), 1e-6f, "rope_mh q_head0[1]");
    check_near(q[2], -sinf(1.0f), 1e-6f, "rope_mh q_head1[0]");
    check_near(q[3],  cosf(1.0f), 1e-6f, "rope_mh q_head1[1]");
    check_near(k[0],  cosf(1.0f) - sinf(1.0f), 1e-6f, "rope_mh k[0]=cos−sin");
    check_near(k[1],  sinf(1.0f) + cosf(1.0f), 1e-6f, "rope_mh k[1]=sin+cos");
}

static void test_rope_pos_zero(void) {
    fprintf(stderr, "── RoPE pos=0 identity ──\n");
    float q[2] = { 0.7f, -0.3f };
    float k[2] = { 1.1f,  2.2f };
    cpu_apply_rotary_emb(q, k, /*pos=*/0, 1, 1, 2, 2, 1.0f);
    check_near(q[0],  0.7f, 1e-7f, "rope_pos0 q[0]");
    check_near(q[1], -0.3f, 1e-7f, "rope_pos0 q[1]");
    check_near(k[0],  1.1f, 1e-7f, "rope_pos0 k[0]");
    check_near(k[1],  2.2f, 1e-7f, "rope_pos0 k[1]");
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_kv_cache(void) {
    fprintf(stderr, "── KV cache new/append/read ──\n");
    CPUKVCache *c = cpu_kv_cache_new(/*max_seq=*/4, /*kv_dim=*/2);
    check_near((float)c->len, 0.0f, 0.0f, "kv len starts 0");

    float k0[2] = { 1.0f, 2.0f };
    float v0[2] = { 3.0f, 4.0f };
    cpu_kv_cache_append(c, k0, v0);
    check_near((float)c->len, 1.0f, 0.0f, "kv len after 1 append");
    check_near(c->k_cache[0], 1.0f, 0.0f, "kv k_cache[0,0]");
    check_near(c->k_cache[1], 2.0f, 0.0f, "kv k_cache[0,1]");
    check_near(c->v_cache[0], 3.0f, 0.0f, "kv v_cache[0,0]");
    check_near(c->v_cache[1], 4.0f, 0.0f, "kv v_cache[0,1]");

    float k1[2] = { 5.0f, 6.0f };
    float v1[2] = { 7.0f, 8.0f };
    cpu_kv_cache_append(c, k1, v1);
    check_near((float)c->len, 2.0f, 0.0f, "kv len after 2 appends");
    check_near(c->k_cache[2], 5.0f, 0.0f, "kv k_cache[1,0]");
    check_near(c->v_cache[3], 8.0f, 0.0f, "kv v_cache[1,1]");

    cpu_kv_cache_free(c);
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_attn_single_pos(void) {
    fprintf(stderr, "── full attention, 1 cached position ──\n");
    CPUKVCache *c = cpu_kv_cache_new(/*max_seq=*/4, /*kv_dim=*/2);
    float k0[2] = { 1.0f, 0.0f }, v0[2] = { 3.0f, 5.0f };
    cpu_kv_cache_append(c, k0, v0);

    /*   q = [1, 0]; score = (1·1)/√2 ≈ 0.7071; softmax of single = 1.0
     *   attn_out = 1.0 · [3, 5] = [3, 5]                              */
    float q[2] = { 1.0f, 0.0f };
    float attn_out[2];
    cpu_full_attention_step(q, c, attn_out, /*num_heads=*/1, /*num_kv_heads=*/1, /*head_dim=*/2);
    check_near(attn_out[0], 3.0f, 1e-6f, "attn1pos out[0]");
    check_near(attn_out[1], 5.0f, 1e-6f, "attn1pos out[1]");

    cpu_kv_cache_free(c);
}

static void test_attn_two_pos(void) {
    fprintf(stderr, "── full attention, 2 cached positions ──\n");
    CPUKVCache *c = cpu_kv_cache_new(4, 2);
    float k0[2] = { 1.0f, 0.0f }, v0[2] = { 2.0f, 0.0f };
    float k1[2] = { 0.0f, 1.0f }, v1[2] = { 0.0f, 4.0f };
    cpu_kv_cache_append(c, k0, v0);
    cpu_kv_cache_append(c, k1, v1);

    /* q = [1, 0]
     * scores = [(1·1)/√2, (1·0)/√2] = [0.7071, 0]
     * softmax: subtract max=0.7071 → [0, -0.7071]
     *          exp → [1.0, 0.4931]; sum = 1.4931
     *          normalised → [0.66978, 0.33022]
     * out = 0.66978·[2,0] + 0.33022·[0,4]
     *     = [1.33956, 1.32088]                                       */
    float q[2] = { 1.0f, 0.0f };
    float attn_out[2];
    cpu_full_attention_step(q, c, attn_out, 1, 1, 2);
    check_near(attn_out[0], 1.33956f, 1e-4f, "attn2pos out[0]");
    check_near(attn_out[1], 1.32088f, 1e-4f, "attn2pos out[1]");

    cpu_kv_cache_free(c);
}

static void test_attn_gqa(void) {
    fprintf(stderr, "── full attention, GQA (2 q-heads share 1 kv-head) ──\n");
    CPUKVCache *c = cpu_kv_cache_new(4, /*kv_dim=*/2);
    float k0[2] = { 1.0f, 0.0f }, v0[2] = { 2.0f, 3.0f };
    cpu_kv_cache_append(c, k0, v0);

    /* num_heads=2, num_kv_heads=1, heads_per_kv=2
     * q = [1,0, 0,1] → head0=[1,0], head1=[0,1]
     * Both map to kv_h=0
     * head 0: dot=1, score=1/√2, softmax(single)=1, out=[2,3]
     * head 1: dot=0, score=0,   softmax(single)=1, out=[2,3]
     * combined attn_out = [2,3, 2,3]                                 */
    float q[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    float attn_out[4];
    cpu_full_attention_step(q, c, attn_out, /*num_heads=*/2, /*num_kv_heads=*/1, /*head_dim=*/2);
    check_near(attn_out[0], 2.0f, 1e-6f, "gqa head0[0]");
    check_near(attn_out[1], 3.0f, 1e-6f, "gqa head0[1]");
    check_near(attn_out[2], 2.0f, 1e-6f, "gqa head1[0]");
    check_near(attn_out[3], 3.0f, 1e-6f, "gqa head1[1]");

    cpu_kv_cache_free(c);
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_sigmoid_gate(void) {
    fprintf(stderr, "── sigmoid gate ──\n");
    float out[4]  = { 1.0f, 2.0f, 3.0f, 4.0f };
    float gate[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  /* all sigmoid(0)=0.5 */
    cpu_apply_sigmoid_gate(out, gate, 4);
    check_near(out[0], 0.5f, 1e-6f, "gate[0]=0.5*1");
    check_near(out[1], 1.0f, 1e-6f, "gate[1]=0.5*2");
    check_near(out[2], 1.5f, 1e-6f, "gate[2]=0.5*3");
    check_near(out[3], 2.0f, 1e-6f, "gate[3]=0.5*4");

    /* Non-trivial gates */
    float o2[2]  = { 2.0f, 2.0f };
    float g2[2]  = { 1.0f, -1.0f };
    cpu_apply_sigmoid_gate(o2, g2, 2);
    check_near(o2[0], 2.0f * 0.7310586f, 1e-5f, "gate sig(+1)*2");
    check_near(o2[1], 2.0f * 0.2689414f, 1e-5f, "gate sig(−1)*2");
}

int main(void) {
    test_rope_basic();
    test_rope_partial();
    test_rope_multihead();
    test_rope_pos_zero();
    test_kv_cache();
    test_attn_single_pos();
    test_attn_two_pos();
    test_attn_gqa();
    test_sigmoid_gate();
    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}

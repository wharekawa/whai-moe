/*
 * test_linear_attn.c — unit tests for GatedDeltaNet primitives.
 *
 * Hand-traced fixtures with tiny dimensions (num_v_heads=2, num_k_heads=1,
 * key_dim=value_dim=2). Two sequential tokens verify state evolution.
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
    else { failed++; fprintf(stderr, "FAIL %s: got %.7f want %.7f\n", what, got, want); }
}

/* ─────────────────────────────────────────────────────────────────── */
static void test_sigmoid(void) {
    fprintf(stderr, "── cpu_sigmoid ──\n");
    check_near(cpu_sigmoid( 0.0f), 0.5f,         1e-7f, "sigmoid(0)");
    check_near(cpu_sigmoid( 1.0f), 0.7310586f,   1e-6f, "sigmoid(1)");
    check_near(cpu_sigmoid(-1.0f), 0.2689414f,   1e-6f, "sigmoid(-1)");
    check_near(cpu_sigmoid( 20.f), 1.0f,         1e-6f, "sigmoid(20) → 1");
    check_near(cpu_sigmoid(-20.f), 0.0f,         1e-6f, "sigmoid(-20) → 0");
}

static void test_softplus(void) {
    fprintf(stderr, "── cpu_softplus ──\n");
    check_near(cpu_softplus( 0.0f),  0.6931472f, 1e-6f, "softplus(0) = log 2");
    check_near(cpu_softplus( 1.0f),  1.3132617f, 1e-6f, "softplus(1)");
    check_near(cpu_softplus(-1.0f),  0.3132617f, 1e-6f, "softplus(-1)");
    check_near(cpu_softplus( 20.0f), 20.0f,      1e-3f, "softplus(20) ~ 20");
    /* softplus(-20) ~= exp(-20) ~ 2e-9; tolerance generous because log1pf precision varies */
    check_near(cpu_softplus(-20.0f), 0.0f,       1e-6f, "softplus(-20) → 0");
}

static void test_rms_norm_bare(void) {
    fprintf(stderr, "── cpu_rms_norm_bare ──\n");
    float x[2] = { 3.0f, 4.0f };
    float out[2];
    cpu_rms_norm_bare(x, out, 2, 1e-6f);
    /* ssq=25, /2=12.5, rms≈3.53553, out = x/rms */
    check_near(out[0], 3.0f / sqrtf(12.5f), 1e-5f, "rms_bare[0]");
    check_near(out[1], 4.0f / sqrtf(12.5f), 1e-5f, "rms_bare[1]");
}

static void test_rms_norm_gated(void) {
    fprintf(stderr, "── cpu_rms_norm_gated ──\n");
    float    x[2] = { 3.0f, 4.0f };
    float    z[2] = { 0.0f, 1.0f };
    uint16_t w[2] = { 0x3F80, 0x3F80 };   /* both 1.0 in BF16 */
    float    out[2];
    cpu_rms_norm_gated(x, z, w, out, 2, 1e-6f);
    float inv_rms = 1.0f / sqrtf(12.5f);
    /* silu(0)=0 → out[0]=0; silu(1) = 1/(1+e^-1) ≈ 0.7310586 */
    check_near(out[0], 0.0f,                                    1e-6f, "gated[0] (silu(0)=0)");
    check_near(out[1], 4.0f * inv_rms * 1.0f * 0.7310586f,      1e-5f, "gated[1]");
}

static void test_conv1d_step(void) {
    fprintf(stderr, "── cpu_conv1d_step ──\n");
    /* 2 channels, kernel size 3, conv_state has K-1 = 2 rows.
     * w[c=0] = [1.0, 2.0, 3.0] (BF16 0x3F80, 0x4000, 0x4040)
     * w[c=1] = [0.5, 0.5, 0.5] (BF16 0x3F00 × 3) */
    uint16_t w[2 * 3] = {
        0x3F80, 0x4000, 0x4040,   /* c=0 weights, oldest..current */
        0x3F00, 0x3F00, 0x3F00,   /* c=1 weights */
    };
    float conv_state[2 * 2] = {
        1.0f, 2.0f,   /* row 0 (older):  [c0=1, c1=2] */
        3.0f, 4.0f,   /* row 1 (newer):  [c0=3, c1=4] */
    };
    float new_input[2] = { 5.0f, 6.0f };
    float out[2];
    cpu_conv1d_step(conv_state, new_input, w, out, /*channels=*/2, /*kernel_size=*/3);

    /* c=0: 1*1 + 3*2 + 5*3 = 22 → silu(22) ≈ 22 */
    float silu_22 = 22.0f / (1.0f + expf(-22.0f));
    /* c=1: 2*0.5 + 4*0.5 + 6*0.5 = 6 → silu(6) ≈ 5.9851 */
    float silu_6  =  6.0f / (1.0f + expf( -6.0f));
    check_near(out[0], silu_22, 1e-4f, "conv1d c=0 silu(22)");
    check_near(out[1], silu_6,  1e-5f, "conv1d c=1 silu(6)");
}

/* ─────────────────────────────────────────────────────────────────── */
/* The big one: 2-token recurrence with hand-calculated state evolution. */

static void test_gated_delta_two_tokens(void) {
    fprintf(stderr, "── cpu_gated_delta_recurrence (2 tokens) ──\n");

    enum { V = 2, K_H = 1, key_dim = 2, value_dim = 2 };
    /* state shape: [V, value_dim, key_dim] = 2*2*2 = 8 */
    float state[V * value_dim * key_dim] = { 0 };

    /* Inputs (same both tokens for traceability) */
    float q[K_H * key_dim]   = { 1.0f, 0.0f };
    float k[K_H * key_dim]   = { 1.0f, 0.0f };
    float v[V * value_dim]   = { 2.0f, 0.0f, 0.0f, 4.0f };  /* v_head 0 = [2,0], v_head 1 = [0,4] */
    float g[V]               = { 0.5f, 0.5f };
    float beta_gate[V]       = { 0.5f, 0.5f };

    /* ── TOKEN 1 ── */
    float out[V * value_dim];
    cpu_gated_delta_recurrence(q, k, v, g, beta_gate, state, out, V, K_H, value_dim, key_dim);

    /* Hand-trace:
     *   v_head 0: state[0,:,:] = [[1,0],[0,0]], output = [1, 0]
     *   v_head 1: state[1,:,:] = [[0,0],[2,0]], output = [0, 2]                            */
    check_near(out[0], 1.0f, 1e-6f, "tok1 out[v0,0]=1");
    check_near(out[1], 0.0f, 1e-6f, "tok1 out[v0,1]=0");
    check_near(out[2], 0.0f, 1e-6f, "tok1 out[v1,0]=0");
    check_near(out[3], 2.0f, 1e-6f, "tok1 out[v1,1]=2");

    /* state checks: v_head 0 */
    check_near(state[0 + 0], 1.0f, 1e-6f, "tok1 S[v0,0,0]=1");
    check_near(state[0 + 1], 0.0f, 1e-6f, "tok1 S[v0,0,1]=0");
    check_near(state[2 + 0], 0.0f, 1e-6f, "tok1 S[v0,1,0]=0");
    check_near(state[2 + 1], 0.0f, 1e-6f, "tok1 S[v0,1,1]=0");
    /* state checks: v_head 1 */
    check_near(state[4 + 0], 0.0f, 1e-6f, "tok1 S[v1,0,0]=0");
    check_near(state[6 + 0], 2.0f, 1e-6f, "tok1 S[v1,1,0]=2");

    /* ── TOKEN 2 (state continues) ── */
    cpu_gated_delta_recurrence(q, k, v, g, beta_gate, state, out, V, K_H, value_dim, key_dim);

    /* Hand-trace token 2:
     *   v_head 0: state pre-decay = [[1,0],[0,0]]
     *             after decay × 0.5: [[0.5,0],[0,0]]
     *             kv_mem = [0.5*1 + 0*0, 0*1 + 0*0] = [0.5, 0]
     *             delta = ([2,0] − [0.5,0]) × 0.5 = [0.75, 0]
     *             state += [[k0*δ0, k1*δ0], [k0*δ1, k1*δ1]]
     *                    = [[1*0.75, 0*0.75], [1*0, 0*0]]
     *                    = [[0.75, 0], [0, 0]]
     *             state = [[0.5+0.75=1.25, 0], [0, 0]]
     *             output = [1.25*1 + 0*0, 0] = [1.25, 0]
     *
     *   v_head 1: state pre-decay = [[0,0],[2,0]]
     *             after decay × 0.5: [[0,0],[1,0]]
     *             kv_mem = [0*1+0*0, 1*1+0*0] = [0, 1]
     *             delta = ([0,4] − [0,1]) × 0.5 = [0, 1.5]
     *             state += [[k*δ0],[k*δ1]] = [[0,0],[1*1.5, 0*1.5]]
     *             state = [[0,0],[1+1.5=2.5, 0]]
     *             output = [0, 2.5*1 + 0] = [0, 2.5]
     */
    check_near(out[0], 1.25f, 1e-6f, "tok2 out[v0,0]=1.25");
    check_near(out[1], 0.0f,  1e-6f, "tok2 out[v0,1]=0");
    check_near(out[2], 0.0f,  1e-6f, "tok2 out[v1,0]=0");
    check_near(out[3], 2.5f,  1e-6f, "tok2 out[v1,1]=2.5");
    check_near(state[0 + 0], 1.25f, 1e-6f, "tok2 S[v0,0,0]=1.25");
    check_near(state[6 + 0], 2.5f,  1e-6f, "tok2 S[v1,1,0]=2.5");
}

/* Grouped-query test: 2 v-heads share 1 k-head, but with different v values.
 * Verified above implicitly (num_k_heads=1 with V=2). Add a 4-V × 2-K test. */
static void test_grouped_query(void) {
    fprintf(stderr, "── grouped-query (V=4, K=2) ──\n");
    enum { V = 4, K_H = 2, key_dim = 2, value_dim = 1 };
    /* state shape: V * value_dim * key_dim = 4 * 1 * 2 = 8 floats */
    float state[V * value_dim * key_dim] = { 0 };

    /* Two k-heads with distinct k/q */
    float q[K_H * key_dim] = { 1.0f, 0.0f,    0.0f, 1.0f };  /* kh0=[1,0], kh1=[0,1] */
    float k[K_H * key_dim] = { 1.0f, 0.0f,    0.0f, 1.0f };
    float v[V * value_dim] = { 2.0f, 3.0f,    5.0f, 7.0f };

    float g[V]         = { 0.5f, 0.5f, 0.5f, 0.5f };
    float beta_gate[V] = { 0.5f, 0.5f, 0.5f, 0.5f };

    float out[V * value_dim];
    cpu_gated_delta_recurrence(q, k, v, g, beta_gate, state, out, V, K_H, value_dim, key_dim);

    /* k_heads_per_v = V/K_H = 2 → v_heads 0,1 map to kh=0; v_heads 2,3 map to kh=1.
     * Each v_head has value_dim=1, key_dim=2.
     * v_head 0: kh=0, k=[1,0], q=[1,0], v=[2], state initially [[0,0]]
     *   decay: 0
     *   kv_mem = 0*1 + 0*0 = 0
     *   delta = (2 - 0)*0.5 = 1
     *   state[0, 0, ki] += k[ki]*1 → state[0, 0, :] = [1, 0]
     *   out = state[0,0,:] · q = 1*1 + 0*0 = 1
     *
     * v_head 1: kh=0 (same), v=[3]
     *   state[1] starts at [[0,0]]
     *   delta = (3 - 0)*0.5 = 1.5
     *   state[1, 0, :] = [1.5, 0]
     *   out = 1.5*1 + 0 = 1.5
     *
     * v_head 2: kh=1, k=[0,1], q=[0,1], v=[5]
     *   delta = (5)*0.5 = 2.5
     *   state[2, 0, ki] += k[ki]*2.5 → state[2, 0, :] = [0, 2.5]
     *   out = 0*0 + 2.5*1 = 2.5
     *
     * v_head 3: kh=1, v=[7]
     *   delta = 7*0.5 = 3.5
     *   state[3, 0, :] = [0, 3.5]
     *   out = 0*0 + 3.5*1 = 3.5                                                     */
    check_near(out[0], 1.0f, 1e-6f, "grp v0 (kh0)");
    check_near(out[1], 1.5f, 1e-6f, "grp v1 (kh0)");
    check_near(out[2], 2.5f, 1e-6f, "grp v2 (kh1)");
    check_near(out[3], 3.5f, 1e-6f, "grp v3 (kh1)");
}

int main(void) {
    test_sigmoid();
    test_softplus();
    test_rms_norm_bare();
    test_rms_norm_gated();
    test_conv1d_step();
    test_gated_delta_two_tokens();
    test_grouped_query();
    fprintf(stderr, "\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}

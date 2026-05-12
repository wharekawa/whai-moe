/*
 * kernels.c — CPU-side numerical primitives.
 *
 * All paths are float32 internally. BF16 weights are decoded on read.
 * Ported to match Flash-MoE bit-for-bit so any divergence is a bug here.
 */

#define _GNU_SOURCE
#include "kernels.h"
#include "manifest.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ============================================================================
 * 4-bit row dequantisation (the inner kernel)
 * ============================================================================ */

void dequant_q4_row(const uint32_t *w_packed,
                    const uint16_t *scales,
                    const uint16_t *biases,
                    int num_groups, int group_size,
                    float *out) {
    int packed_per_group = group_size / 8;
    for (int g = 0; g < num_groups; g++) {
        float scale = bf16_to_f32(scales[g]);
        float bias  = bf16_to_f32(biases[g]);
        for (int p = 0; p < packed_per_group; p++) {
            uint32_t packed = w_packed[g * packed_per_group + p];
            int base = g * group_size + p * 8;
            for (int n = 0; n < 8; n++) {
                uint32_t nibble = (packed >> (n * 4)) & 0xFu;
                out[base + n] = (float)nibble * scale + bias;
            }
        }
    }
}

/* ============================================================================
 * embed_lookup — token id → hidden[HIDDEN_DIM]
 * ============================================================================ */

void embed_lookup(WeightFile *wf, int token_id, float *out) {
    /* Use manifest_find directly so kernels.c stays free of weights.c
     * (which pulls in libvulkan via vulkan_ctx.h). */
    TensorInfo *w_info = wf ? manifest_find(wf->manifest, "model.embed_tokens.weight") : NULL;
    TensorInfo *s_info = wf ? manifest_find(wf->manifest, "model.embed_tokens.scales") : NULL;
    TensorInfo *b_info = wf ? manifest_find(wf->manifest, "model.embed_tokens.biases") : NULL;

    if (!w_info || !s_info || !b_info) {
        fprintf(stderr, "ERROR: embed_tokens.{weight,scales,biases} not in manifest\n");
        memset(out, 0, HIDDEN_DIM * sizeof(float));
        return;
    }

    int packed_cols = w_info->shape[1];   /* 512 for Qwen3.5 */
    int num_groups  = s_info->shape[1];   /* 64               */
    int group_size  = HIDDEN_DIM / num_groups;

    const uint32_t *W = (const uint32_t *)((const char *)wf->data + w_info->offset);
    const uint16_t *S = (const uint16_t *)((const char *)wf->data + s_info->offset);
    const uint16_t *B = (const uint16_t *)((const char *)wf->data + b_info->offset);

    const uint32_t *w_row = W + (size_t)token_id * packed_cols;
    const uint16_t *s_row = S + (size_t)token_id * num_groups;
    const uint16_t *b_row = B + (size_t)token_id * num_groups;

    dequant_q4_row(w_row, s_row, b_row, num_groups, group_size, out);
}

/* ============================================================================
 * cpu_rms_norm
 *   rms = sqrt(mean(x²) + eps)
 *   out[i] = (x[i] / rms) * w[i]
 * ============================================================================ */

void cpu_rms_norm(const float *x, const uint16_t *w_bf16,
                  float *out, int dim, float eps) {
    double ssq = 0.0;
    for (int i = 0; i < dim; i++) ssq += (double)x[i] * (double)x[i];
    float rms = (float)sqrt(ssq / (double)dim + (double)eps);
    float inv = 1.0f / rms;
    for (int i = 0; i < dim; i++) {
        out[i] = x[i] * inv * bf16_to_f32(w_bf16[i]);
    }
}

/* ============================================================================
 * cpu_softmax — numerically stable, in place
 * ============================================================================ */

void cpu_softmax(float *x, int dim) {
    if (dim <= 0) return;
    float m = x[0];
    for (int i = 1; i < dim; i++) if (x[i] > m) m = x[i];
    double sum = 0.0;
    for (int i = 0; i < dim; i++) {
        float e = expf(x[i] - m);
        x[i]    = e;
        sum    += (double)e;
    }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < dim; i++) x[i] *= inv;
}

/* ============================================================================
 * cpu_argmax — first-maximum-wins linear scan
 * ============================================================================ */

int cpu_argmax(const float *x, int dim) {
    if (dim <= 0) return -1;
    int   best   = 0;
    float best_v = x[0];
    for (int i = 1; i < dim; i++) {
        if (x[i] > best_v) { best_v = x[i]; best = i; }
    }
    return best;
}

/* ============================================================================
 * GatedDeltaNet primitives (Step 3.6)
 * Mirrors Flash-MoE infer.m:2350-2632 bit-for-bit.
 * ============================================================================ */

void cpu_rms_norm_bare(const float *x, float *out, int dim, float eps) {
    double ssq = 0.0;
    for (int i = 0; i < dim; i++) ssq += (double)x[i] * (double)x[i];
    float inv_rms = (float)(1.0 / sqrt(ssq / (double)dim + (double)eps));
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv_rms;
}

void cpu_rms_norm_gated(const float *x, const float *z, const uint16_t *w_bf16,
                        float *out, int dim, float eps) {
    double ssq = 0.0;
    for (int i = 0; i < dim; i++) ssq += (double)x[i] * (double)x[i];
    float inv_rms = (float)(1.0 / sqrt(ssq / (double)dim + (double)eps));
    for (int i = 0; i < dim; i++) {
        float w      = bf16_to_f32(w_bf16[i]);
        float silu_z = z[i] / (1.0f + expf(-z[i]));
        out[i] = x[i] * inv_rms * w * silu_z;
    }
}

void cpu_conv1d_step(const float *conv_state,
                     const float *new_input,
                     const uint16_t *w_bf16,
                     float *out,
                     int channels, int kernel_size) {
    for (int c = 0; c < channels; c++) {
        float acc = 0.0f;
        for (int k = 0; k < kernel_size - 1; k++) {
            float w = bf16_to_f32(w_bf16[c * kernel_size + k]);
            acc += conv_state[k * channels + c] * w;
        }
        float w_last = bf16_to_f32(w_bf16[c * kernel_size + (kernel_size - 1)]);
        acc += new_input[c] * w_last;
        /* SiLU is applied INSIDE conv1d_step in Flash-MoE (infer.m:889). */
        out[c] = acc / (1.0f + expf(-acc));   /* silu(acc) = acc * sigmoid(acc) */
    }
}

/* ============================================================================
 * Full multi-head attention primitives (Step 3.7)
 * Mirrors Flash-MoE infer.m:2025-2331 bit-for-bit.
 * ============================================================================ */

#include <stdlib.h>   /* malloc/free for cache + scratch */

CPUKVCache *cpu_kv_cache_new(int max_seq, int kv_dim) {
    CPUKVCache *c = calloc(1, sizeof(*c));
    c->max_seq = max_seq;
    c->kv_dim  = kv_dim;
    c->len     = 0;
    c->k_cache = calloc((size_t)max_seq * kv_dim, sizeof(float));
    c->v_cache = calloc((size_t)max_seq * kv_dim, sizeof(float));
    return c;
}

void cpu_kv_cache_free(CPUKVCache *c) {
    if (!c) return;
    free(c->k_cache);
    free(c->v_cache);
    free(c);
}

void cpu_kv_cache_append(CPUKVCache *c, const float *k, const float *v) {
    if (!c || c->len >= c->max_seq) return;
    size_t off = (size_t)c->len * c->kv_dim;
    memcpy(c->k_cache + off, k, c->kv_dim * sizeof(float));
    memcpy(c->v_cache + off, v, c->kv_dim * sizeof(float));
    c->len++;
}

void cpu_apply_rotary_emb(float *q, float *k,
                          int pos,
                          int num_heads, int num_kv_heads,
                          int head_dim, int rotary_dim,
                          float theta) {
    int half = rotary_dim / 2;
    for (int h = 0; h < num_heads; h++) {
        float *qh = q + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float freq  = 1.0f / powf(theta, (float)(2 * i) / (float)rotary_dim);
            float angle = (float)pos * freq;
            float c_a   = cosf(angle), s_a = sinf(angle);
            float q0 = qh[i],  q1 = qh[i + half];
            qh[i]        = q0 * c_a - q1 * s_a;
            qh[i + half] = q0 * s_a + q1 * c_a;
        }
    }
    for (int h = 0; h < num_kv_heads; h++) {
        float *kh = k + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float freq  = 1.0f / powf(theta, (float)(2 * i) / (float)rotary_dim);
            float angle = (float)pos * freq;
            float c_a   = cosf(angle), s_a = sinf(angle);
            float k0 = kh[i],  k1 = kh[i + half];
            kh[i]        = k0 * c_a - k1 * s_a;
            kh[i + half] = k0 * s_a + k1 * c_a;
        }
    }
}

void cpu_full_attention_step(const float *q,
                             const CPUKVCache *kv,
                             float *attn_out,
                             int num_heads, int num_kv_heads, int head_dim) {
    int   heads_per_kv = num_heads / num_kv_heads;
    int   kv_dim       = num_kv_heads * head_dim;
    float scale        = 1.0f / sqrtf((float)head_dim);
    float *scores      = malloc((size_t)kv->len * sizeof(float));

    /* attn_out starts zero — we add into it */
    memset(attn_out, 0, (size_t)num_heads * head_dim * sizeof(float));

    for (int h = 0; h < num_heads; h++) {
        int kv_h = h / heads_per_kv;
        const float *qh = q + (size_t)h * head_dim;

        /* scores[p] = (q · k_cache[p, kv_h]) · 1/√head_dim */
        for (int p = 0; p < kv->len; p++) {
            const float *kp = kv->k_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) dot += qh[d] * kp[d];
            scores[p] = dot * scale;
        }
        cpu_softmax(scores, kv->len);

        float *oh = attn_out + (size_t)h * head_dim;
        for (int p = 0; p < kv->len; p++) {
            const float *vp = kv->v_cache + (size_t)p * kv_dim + (size_t)kv_h * head_dim;
            float s = scores[p];
            for (int d = 0; d < head_dim; d++) oh[d] += s * vp[d];
        }
    }
    free(scores);
}

void cpu_apply_sigmoid_gate(float *attn_out, const float *gate, int n) {
    for (int i = 0; i < n; i++) {
        float g = 1.0f / (1.0f + expf(-gate[i]));
        attn_out[i] *= g;
    }
}

/* ─────────────────────────────────────────────────────────────────── */

void cpu_gated_delta_recurrence(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta_gate,
    float *state, float *output,
    int num_v_heads, int num_k_heads,
    int value_dim, int key_dim)
{
    int k_heads_per_v = num_v_heads / num_k_heads;   /* must be exact division */

    for (int vh = 0; vh < num_v_heads; vh++) {
        int kh        = vh / k_heads_per_v;
        float decay   = g[vh];
        float b_gate  = beta_gate[vh];

        float *S      = state  + (size_t)vh * value_dim * key_dim;
        const float *k_h = k   + (size_t)kh * key_dim;
        const float *q_h = q   + (size_t)kh * key_dim;
        const float *v_h = v   + (size_t)vh * value_dim;
        float       *o_h = output + (size_t)vh * value_dim;

        /* 1) Decay the entire state. */
        for (int i = 0; i < value_dim * key_dim; i++) S[i] *= decay;

        /* 2) For each vi: predict (kv_mem), compute δ, rank-1 update of S. */
        for (int vi = 0; vi < value_dim; vi++) {
            float kv_mem = 0.0f;
            for (int ki = 0; ki < key_dim; ki++) {
                kv_mem += S[vi * key_dim + ki] * k_h[ki];
            }
            float delta = (v_h[vi] - kv_mem) * b_gate;
            for (int ki = 0; ki < key_dim; ki++) {
                S[vi * key_dim + ki] += k_h[ki] * delta;
            }
        }

        /* 3) Read out: o[vi] = Σ_ki S[vi, ki] * q[ki]. */
        for (int vi = 0; vi < value_dim; vi++) {
            float sum = 0.0f;
            for (int ki = 0; ki < key_dim; ki++) {
                sum += S[vi * key_dim + ki] * q_h[ki];
            }
            o_h[vi] = sum;
        }
    }
}

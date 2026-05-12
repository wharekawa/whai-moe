/*
 * kernels.h — CPU-side numerical primitives.
 *
 * These are the operations Flash-MoE also runs on the CPU side:
 *  - bf16_to_f32     : BF16 (uint16) → float32 reinterpret + shift
 *  - dequant_q4_row  : unpack one quantized row (4-bit, group-scale+bias)
 *  - embed_lookup    : token id → hidden[4096] via the embed_tokens.* tensors
 *  - cpu_rms_norm    : RMSNorm with BF16 weight vector, eps=1e-6
 *  - cpu_softmax     : numerically stable in-place softmax
 *  - cpu_argmax      : linear scan, returns index of first maximum
 *
 * No Vulkan deps. Used by both the inference engine and the unit tests.
 */

#ifndef WHAI_KERNELS_H
#define WHAI_KERNELS_H

#include <stdint.h>
#include "whai_types.h"

/* IEEE-conformant BF16 → F32: pad the trailing 16 fraction bits with zeros. */
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } cvt;
    cvt.u = (uint32_t)b << 16;
    return cvt.f;
}

/* Dequantize one row of the standard Flash-MoE 4-bit format.
 *
 * Within each row, the row is split into `num_groups` groups of
 * `group_size` elements. `group_size` MUST be a multiple of 8 (one uint32
 * packs 8 nibbles, lowest nibble = element 0).
 *
 *   w_packed[g * packed_per_group + p]  ← uint32, 8 nibbles
 *   scales[g]                            ← BF16
 *   biases[g]                            ← BF16
 *   out[g * group_size + p * 8 + n]      ← float
 *
 * Per Flash-MoE: out = (float)nibble * scale + bias.
 */
void dequant_q4_row(const uint32_t *w_packed,
                    const uint16_t *scales,
                    const uint16_t *biases,
                    int num_groups, int group_size,
                    float *out);

/* Token id → hidden[HIDDEN_DIM] embedding row.
 * Looks up "model.embed_tokens.weight/scales/biases" in the WeightFile manifest
 * and dequantises the row in-place into `out`. Writes zeros + warns if tensors missing.
 *
 * WeightFile is defined in whai_types.h (anonymous struct typedef) so we use
 * the typedef directly rather than forward-declaring a tagged struct. */
void embed_lookup(WeightFile *wf, int token_id, float *out);

/* RMSNorm: out = (x / sqrt(mean(x²) + eps)) * bf16_to_f32(w[i]) */
void cpu_rms_norm(const float *x, const uint16_t *w_bf16,
                  float *out, int dim, float eps);

/* In-place numerically stable softmax: subtract max, exp, divide by sum. */
void cpu_softmax(float *x, int dim);

/* Returns the index of the first maximum. */
int  cpu_argmax(const float *x, int dim);

/* ============================================================================
 * GatedDeltaNet linear-attention primitives (Step 3.6)
 * ============================================================================ */

#include <math.h>

static inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* Numerically stable softplus: log(1 + exp(x)).
 * Stable form: max(x, 0) + log(1 + exp(-|x|))                            */
static inline float cpu_softplus(float x) {
    float ax = fabsf(x);
    float pos = (x > 0.0f) ? x : 0.0f;
    return pos + log1pf(expf(-ax));
}

/* RMS norm with NO learned weight (used for q/k per-head normalisation). */
void cpu_rms_norm_bare(const float *x, float *out, int dim, float eps);

/* RMSNormGated:  out[i] = (x[i] / rms(x)) * bf16_to_f32(w[i]) * silu(z[i])
 * Used per v-head as the output gate inside linear attention.            */
void cpu_rms_norm_gated(const float *x, const float *z, const uint16_t *w_bf16,
                        float *out, int dim, float eps);

/* Depthwise causal conv1d, single time step. Mirrors Flash-MoE exactly:
 *   for each channel c:
 *     acc = Σ_{k=0..K-2}  conv_state[k, c] * w[c, k]      (oldest first)
 *         +              new_input[c]    * w[c, K-1]      (current)
 *     out[c] = silu(acc)
 *
 * Caller is responsible for updating conv_state after the call
 * (shift left by one row, append new_input at row K-2).
 *
 * w layout: BF16 [channels * kernel_size] flattened, [c, k] = w_bf16[c*K + k]. */
void cpu_conv1d_step(const float *conv_state,
                     const float *new_input,
                     const uint16_t *w_bf16,
                     float *out,
                     int channels, int kernel_size);

/* The core GatedDeltaNet recurrence (Flash-MoE infer.m:2538-2580):
 *
 *   For each v_head h (mapped to k_head kh = h / k_heads_per_v):
 *     decay: S[h, :, :] *= g[h]
 *     for each vi:
 *        kv_mem = Σ_ki S[h, vi, ki] * k[kh, ki]
 *        δ      = (v[h, vi] − kv_mem) * β_gate[h]
 *        S[h, vi, ki] += k[kh, ki] * δ        ∀ ki                   (rank-1 update)
 *     for each vi:
 *        out[h, vi] = Σ_ki S[h, vi, ki] * q[kh, ki]
 *
 * Where (precomputed by the caller from raw α, β, A_log, dt_bias):
 *   g[h]      = exp(−exp(A_log[h]) * softplus(α[h] + dt_bias[h]))
 *   β_gate[h] = sigmoid(β[h])
 *
 * Dimensions:
 *   q, k         : [num_k_heads * key_dim]
 *   v, output    : [num_v_heads * value_dim]
 *   g, beta_gate : [num_v_heads]
 *   state        : [num_v_heads * value_dim * key_dim] (mutated in place)
 *
 * num_v_heads must be divisible by num_k_heads. */
void cpu_gated_delta_recurrence(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta_gate,
    float *state,                         /* in/out [v_heads * value_dim * key_dim] */
    float *output,                        /* out    [v_heads * value_dim]            */
    int num_v_heads, int num_k_heads,
    int value_dim, int key_dim);

/* ============================================================================
 * Full multi-head attention primitives (Step 3.7)
 *
 * Qwen3.5 uses GQA + partial RoPE + per-head Q/K RMSNorm + sigmoid-gated Q.
 * Helpers here are dimension-parametric so tests can run with tiny shapes.
 * ============================================================================ */

typedef struct {
    float *k_cache;     /* [max_seq * kv_dim]   row-major over (position, kv_h*head+d) */
    float *v_cache;     /* [max_seq * kv_dim] */
    int    len;          /* current cached length                                       */
    int    max_seq;
    int    kv_dim;       /* = num_kv_heads * head_dim                                   */
} CPUKVCache;

CPUKVCache *cpu_kv_cache_new (int max_seq, int kv_dim);
void        cpu_kv_cache_free(CPUKVCache *c);
/* Append one (k, v) pair at the next free slot; bumps len.  No-op if full. */
void        cpu_kv_cache_append(CPUKVCache *c, const float *k, const float *v);

/* MLX-style partial-rotary RoPE.  Mirrors Flash-MoE infer.m:2025-2059 exactly.
 *
 *   pairs are (x[i], x[i + half]) where half = rotary_dim / 2
 *   only the first rotary_dim of each head_dim is rotated
 *   freq[i] = 1 / theta^(2i / rotary_dim)
 *   x[i]     <- x[i]      * cos(pos·freq) − x[i+half] * sin(pos·freq)
 *   x[i+h]  <- x[i]      * sin(pos·freq) + x[i+half] * cos(pos·freq)
 *
 * In place. q has num_heads heads, k has num_kv_heads heads (GQA).
 */
void cpu_apply_rotary_emb(float *q, float *k,
                          int pos,
                          int num_heads, int num_kv_heads,
                          int head_dim, int rotary_dim,
                          float theta);

/* Scaled-dot-product attention for ONE NEW QUERY against the whole KV cache.
 * GQA: query head h maps to kv_head h / heads_per_kv (= num_heads/num_kv_heads).
 *
 *   For each query head h:
 *     for p in [0, kv.len):  score[p] = (q[h] · k_cache[p, kv_h]) / sqrt(head_dim)
 *     softmax(score)
 *     attn_out[h] = Σ_p score[p] · v_cache[p, kv_h]
 *
 * Caller is responsible for appending the current token's k, v to the cache
 * BEFORE calling this (so the current token can attend to itself). */
void cpu_full_attention_step(const float *q,
                             const CPUKVCache *kv,
                             float *attn_out,
                             int num_heads, int num_kv_heads, int head_dim);

/* Qwen's gated Q: multiply attention output element-wise by sigmoid(gate). */
void cpu_apply_sigmoid_gate(float *attn_out, const float *gate, int n);

#endif /* WHAI_KERNELS_H */

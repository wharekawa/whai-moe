/*
 * dequant_q4.cuh — 4-bit weight dequantisation, CUDA version.
 *
 * Direct port of shaders/dequant_q4.comp with these adaptations:
 *   - blockDim.x = 64  (matches GLSL local_size_x for numerical parity)
 *   - gridDim.x  = n_groups
 *   - Each block dequantises ONE quantisation group of 64 elements.
 *   - Each thread writes one float output element.
 *   - W, S, B all point at the SAME packed-expert buffer; the *_offset
 *     args (in uint32 words) pick the sub-region (gate / up / down).
 *
 * Layout (Flash-MoE packed format):
 *   W[]  : uint32 packing 8 nibbles, lowest nibble = element 0 of the 8
 *   S[]  : uint32 packing 2 BF16 scales per word
 *   B[]  : uint32 packing 2 BF16 biases per word
 *   out  : float32, written from index 0 (callers use separate buffers)
 *
 * Bit-identical to cpu_dequant_q4_row within 1e-4 (well within float
 * round-off; the math is the same).
 */

#ifndef WHAI_CUDA_KERNEL_DEQUANT_Q4_CUH
#define WHAI_CUDA_KERNEL_DEQUANT_Q4_CUH

#include <cuda_runtime.h>
#include <stdint.h>

/* group_size and packed_per_group are constants in our format (Qwen3.5):
 *   group_size       = 64
 *   packed_per_group = group_size / 8 = 8
 * These match GROUP_SIZE in ../vulkan_infer/whai_config.h. */
#define CUDA_DEQUANT_GROUP_SIZE        64
#define CUDA_DEQUANT_PACKED_PER_GROUP  (CUDA_DEQUANT_GROUP_SIZE / 8)

/* BF16 → F32 reinterpret (same trick as bf16_to_f32 in kernels.h) */
__device__ __forceinline__ float bf16_to_f32_dev(uint32_t bf16) {
    return __uint_as_float((bf16 & 0xFFFFu) << 16);
}

__device__ __forceinline__ uint32_t bf16_pick(uint32_t word, uint32_t pick_hi) {
    return pick_hi ? (word >> 16) : (word & 0xFFFFu);
}

extern "C" __global__
void dequant_q4(const uint32_t * __restrict__ W,
                const uint32_t * __restrict__ S,
                const uint32_t * __restrict__ B,
                float          * __restrict__ out,
                int n_groups,
                int w_offset,           /* offsets in uint32 words within W/S/B */
                int s_offset,
                int b_offset)
{
    int g   = blockIdx.x;
    int tid = threadIdx.x;
    if (g >= n_groups) return;
    if (tid >= CUDA_DEQUANT_GROUP_SIZE) return;

    /* 1) Locate this thread's nibble */
    int  w_idx      = w_offset + g * CUDA_DEQUANT_PACKED_PER_GROUP + (tid >> 3);
    int  nibble_pos = tid & 7;
    uint32_t packed = W[w_idx];
    uint32_t nibble = (packed >> (nibble_pos * 4)) & 0xFu;

    /* 2) Resolve this block's scale + bias from the BF16-packed buffers */
    uint32_t s_word = S[s_offset + (g >> 1)];
    uint32_t b_word = B[b_offset + (g >> 1)];
    float    scale  = bf16_to_f32_dev(bf16_pick(s_word, g & 1u));
    float    bias   = bf16_to_f32_dev(bf16_pick(b_word, g & 1u));

    /* 3) Write the dequantised value */
    out[g * CUDA_DEQUANT_GROUP_SIZE + tid] = (float)nibble * scale + bias;
}

#endif /* WHAI_CUDA_KERNEL_DEQUANT_Q4_CUH */

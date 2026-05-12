/*
 * whai_config.h — Qwen3.5-397B-A17B model constants
 *
 * Constants ported verbatim from Flash-MoE (Dan Woods, MIT).
 * https://github.com/danveloper/flash-moe
 */

#ifndef WHAI_CONFIG_H
#define WHAI_CONFIG_H

/* Architecture */
#define HIDDEN_DIM          4096
#define NUM_LAYERS          60
#define NUM_ATTN_HEADS      32
#define NUM_KV_HEADS        2
#define HEAD_DIM            256
#define VOCAB_SIZE          248320
#define RMS_NORM_EPS        1e-6f

/* Mixture-of-Experts */
#define NUM_EXPERTS         512
#define NUM_EXPERTS_PER_TOK 10        /* model trained with 10; we default to K=4 */
#define K_DEFAULT           4
#define MAX_K               8         /* hard cap on activated experts per layer */
#define MOE_INTERMEDIATE    1024
#define SHARED_INTERMEDIATE 1024
#define FULL_ATTN_INTERVAL  4         /* every 4th layer uses full attention */
#define GROUP_SIZE          64        /* quantisation group size */
#define BITS                4         /* 4-bit experts (only quant we support in v0.1) */

/* GatedDeltaNet linear attention */
#define LINEAR_NUM_V_HEADS  64
#define LINEAR_NUM_K_HEADS  16
#define LINEAR_KEY_DIM      128
#define LINEAR_VALUE_DIM    128
#define LINEAR_TOTAL_KEY    (LINEAR_NUM_K_HEADS * LINEAR_KEY_DIM)    /* 2048 */
#define LINEAR_TOTAL_VALUE  (LINEAR_NUM_V_HEADS * LINEAR_VALUE_DIM)  /* 8192 */
#define LINEAR_CONV_DIM     (LINEAR_TOTAL_KEY * 2 + LINEAR_TOTAL_VALUE)
#define CONV_KERNEL_SIZE    4

/* Full attention */
#define ROPE_THETA          10000000.0f
#define PARTIAL_ROTARY      0.25f
#define ROTARY_DIM          (int)(HEAD_DIM * PARTIAL_ROTARY)         /* 64 */

/* Expert packed binary layout (4-bit) */
#define EXPERT_SIZE         7077888
#define GATE_W_OFF          0
#define GATE_S_OFF          2097152
#define GATE_B_OFF          2228224
#define UP_W_OFF            2359296
#define UP_S_OFF            4456448
#define UP_B_OFF            4587520
#define DOWN_W_OFF          4718592
#define DOWN_S_OFF          6815744
#define DOWN_B_OFF          6946816

/* On-disk expert file */
#define EXPERTS_PER_LAYER   NUM_EXPERTS
#define LAYER_FILE_SIZE     ((size_t)EXPERTS_PER_LAYER * EXPERT_SIZE)  /* 3.63 GB */

/* KV cache */
#define MAX_SEQ_LEN         8192      /* v0.1: 8K ctx. Flash-MoE supports 1M */
#define GPU_KV_SEQ          8192

/* Special tokens (Qwen3.5) */
#define EOS_TOKEN_1         248046
#define EOS_TOKEN_2         248044
#define THINK_START_TOKEN   248068
#define THINK_END_TOKEN     248069

/* I/O pool */
#define NUM_IO_THREADS      4

#endif /* WHAI_CONFIG_H */

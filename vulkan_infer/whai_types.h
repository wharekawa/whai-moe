/*
 * whai_types.h — Top-level type definitions ("the seams").
 *
 * Every major piece of state in whai-moe has a struct here.
 * Read this file first to understand the architecture.
 */

#ifndef WHAI_TYPES_H
#define WHAI_TYPES_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>      /* off_t, ssize_t */
#include <pthread.h>
#include <vulkan/vulkan.h>

#include "whai_config.h"

/* ============================================================================
 * Vulkan context — created once at startup, owns all device resources
 * ============================================================================ */

typedef struct {
    VkInstance       instance;
    VkPhysicalDevice phys_dev;
    VkDevice         device;
    uint32_t         compute_qf;          /* compute queue family index */
    VkQueue          compute_q;
    VkCommandPool    cmd_pool;
    VkDescriptorPool desc_pool;
    VkPipelineCache  pipeline_cache;

    /* Physical device memory type indices, resolved once */
    int32_t          host_coherent_idx;   /* HOST_VISIBLE | HOST_COHERENT */
    int32_t          device_local_idx;    /* DEVICE_LOCAL */

    /* Limits */
    uint64_t         max_alloc_size;
    uint32_t         max_workgroup_size;
} VulkanCtx;

/* ============================================================================
 * Expert staging slot — the heart of the SSD→GPU pipeline
 *
 * Each slot pairs:
 *   - host_buf:   host-visible, host-coherent VkBuffer. pread() writes here
 *                 directly via the persistent `mapped` pointer.
 *   - device_buf: device-local VkBuffer. compute shaders read from here.
 *
 * vkCmdCopyBuffer(host_buf → device_buf) bridges them.
 * Both are allocated ONCE at session init and reused for every expert load.
 * ============================================================================ */

typedef struct {
    VkBuffer        host_buf;
    VkDeviceMemory  host_mem;
    void           *mapped;          /* persistent map; pread target */

    VkBuffer        device_buf;
    VkDeviceMemory  device_mem;

    size_t          capacity;        /* EXPERT_SIZE */
} ExpertSlot;

/* ============================================================================
 * Staging pool — two sets of MAX_K slots for cross-layer double buffering
 *
 *   active:   set the GPU is reading from for THIS layer's expert compute
 *   staging:  set the I/O pool is filling for NEXT layer's experts
 *
 * At each layer boundary the pointers swap.
 * ============================================================================ */

typedef struct {
    ExpertSlot     slots_A[MAX_K];
    ExpertSlot     slots_B[MAX_K];
    ExpertSlot    *active;           /* points at slots_A or slots_B */
    ExpertSlot    *staging;          /* points at the other one */

    /* Per-slot fences signalled when vkCmdCopyBuffer completes */
    VkFence         copy_fence[MAX_K];
    VkCommandBuffer copy_cmd[MAX_K];

    int             active_K;        /* how many slots are live in active set */
} ExpertStagingPool;

/* ============================================================================
 * I/O pool — persistent pthread pool of NUM_IO_THREADS workers
 *
 * Dispatch is via condition-variable broadcast (no pthread_create per layer).
 * Workers stripe tasks by thread id: for (i=tid; i<N; i+=NUM_IO_THREADS).
 * Sync mode: io_pool_dispatch() blocks until all preads complete.
 * Async mode: io_pool_start() returns immediately; io_pool_wait() joins.
 * ============================================================================ */

typedef struct {
    int      fd;
    void    *dst;             /* host-coherent staging buffer's mapped pointer */
    off_t    offset;          /* file offset = expert_idx * EXPERT_SIZE */
    size_t   size;            /* EXPERT_SIZE bytes */
    ssize_t  result;          /* set by worker: bytes pread'd, -1 on error */
} IOTask;

typedef struct {
    pthread_t         threads[NUM_IO_THREADS];
    pthread_mutex_t   mutex;
    pthread_cond_t    work_ready;
    pthread_cond_t    work_done;
    IOTask           *tasks;
    int               num_tasks;
    int               tasks_completed;   /* worker counter */
    int               generation;        /* cond predicate */
    volatile int      shutdown;
    int               initialised;
    int               async;             /* 1 = caller will wait explicitly */
} IOPool;

/* ============================================================================
 * Non-expert weights — mmap'd model_weights.bin + JSON manifest
 * ============================================================================ */

typedef struct {
    char    *name;
    size_t   offset;          /* byte offset into model_weights.bin */
    size_t   size;
    char     dtype[8];        /* "F32" "F16" "BF16" "U32" (4-bit packed) */
    int      ndim;
    int      shape[4];
} TensorInfo;

/* Hash table for O(1) tensor lookup. FNV-1a, open addressing, linear probe.
 * 8192 buckets = ~4× safetensors count of 2092. */
#define TENSOR_HT_SIZE 8192

typedef struct {
    const char *key;
    TensorInfo *value;
} TensorHTEntry;

typedef struct {
    TensorInfo    *entries;
    int            count;
    int            capacity;
    TensorHTEntry  ht[TENSOR_HT_SIZE];
    int            ht_built;
} TensorManifest;

typedef struct {
    void           *data;             /* mmap base, PROT_READ, MAP_PRIVATE */
    size_t          size;
    TensorManifest *manifest;

    /* Device-local copy. For v0.1 we copy the entire 5.5 GB to VRAM at init. */
    VkBuffer        device_buf;
    VkDeviceMemory  device_mem;
} WeightFile;

/* ============================================================================
 * Per-layer expert file — one packed_experts/layer_XX.bin per layer
 *
 * mmap_base + fd together let us choose memcpy-from-mmap (page-cache hit)
 * or pread (cold).  v0.1 just uses pread; mmap_base is reserved for v0.2.
 * ============================================================================ */

typedef struct {
    int    fd;
    void  *mmap_base;
    size_t mmap_size;
} LayerExpertFile;

/* ============================================================================
 * Per-layer runtime state (linear-attn recurrent state OR KV cache pointer)
 * ============================================================================ */

typedef struct {
    /* Linear attention (GatedDeltaNet) recurrent state — 45 of 60 layers */
    float *S;                 /* [LINEAR_NUM_V_HEADS][LINEAR_VALUE_DIM][LINEAR_KEY_DIM] */
    float *conv_state;        /* [CONV_KERNEL_SIZE][LINEAR_CONV_DIM] */

    /* Full attention KV cache — 15 of 60 layers */
    VkBuffer        kv_k_buf;
    VkBuffer        kv_v_buf;
    VkDeviceMemory  kv_k_mem;
    VkDeviceMemory  kv_v_mem;
    int             kv_len;   /* current cached sequence length */
} LayerState;

/* ============================================================================
 * Per-phase timing accumulators (instrumented via --timing flag)
 * ============================================================================ */

typedef struct {
    double input_norm;
    double cmd1_submit;
    double cmd1_wait;
    double cpu_attn;
    double cmd2_encode;
    double cmd2_wait;
    double routing_cpu;
    double expert_io;          /* parallel pread time */
    double expert_copy;        /* host→device vkCmdCopyBuffer time */
    double cmd3_encode;
    double total;
    int    count;
} LayerTiming;

/* ============================================================================
 * Top-level context handed around the inference engine
 * ============================================================================ */

typedef struct {
    VulkanCtx          vk;
    IOPool             iop;
    ExpertStagingPool  staging;
    WeightFile        *weights;
    LayerExpertFile    layer_files[NUM_LAYERS];
    LayerState         layer_state[NUM_LAYERS];

    int                K;          /* runtime-selected experts per token */
    int                timing_on;
    LayerTiming        timing;
} WhaiCtx;

#endif /* WHAI_TYPES_H */

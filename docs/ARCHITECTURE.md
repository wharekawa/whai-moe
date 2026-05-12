# whai-moe architecture

## The single biggest divergence from Flash-MoE

Flash-MoE runs on Apple Silicon, where Metal exposes the GPU and CPU as a
single unified-memory pool. The mmap'd weight file can be wrapped *directly*
as an `MTLBuffer` — no copy, no staging.

On Linux with discrete-GPU Vulkan, there is no unified memory. Host RAM and
VRAM are physically separate. Every byte the GPU reads has to traverse PCIe.

`whai-moe` bridges this with a **pre-allocated host-coherent →
device-local VkBuffer staging pool**, allocated once at session start and
reused for the lifetime of the process.

## The staging pool, in detail

```
ExpertStagingPool
├── slots_A[MAX_K]    ── active set: GPU reads experts from here this layer
└── slots_B[MAX_K]    ── staging set: pread() filling for next layer
```

Each `ExpertSlot` holds two VkBuffers:

```
ExpertSlot
├── host_buf  (VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
│              HOST_VISIBLE | HOST_COHERENT,
│              vkMapMemory at init → `mapped` pointer)
│   ↑
│   pread() writes EXPERT_SIZE = 7,077,888 bytes directly to `mapped`
│
└── device_buf (VK_BUFFER_USAGE_TRANSFER_DST_BIT | STORAGE_BUFFER_BIT,
                DEVICE_LOCAL)
    ↑
    vkCmdCopyBuffer(host_buf → device_buf, full region)
    Compute shaders read from device_buf at PCIe-free VRAM bandwidth.
```

**Memory cost:**
- `2 sets × MAX_K(=8) × EXPERT_SIZE(=6.75 MB)` = **108 MB host RAM** (mapped)
- Same amount in **device-local VRAM**
- Both numbers are constant — independent of how many tokens we generate.

## The async overlap pattern

Within one layer's forward pass, after routing decides K expert indices:

```
                  time ──►
GPU:  [shared expert prep][CMD2 routing][===wait===][CMD3 expert compute]
SSD:  [io_pool_start]─────────[K parallel pread()]──[io_pool_wait]
                                                    [vkCmdCopyBuffer × K]
                                                    [staging_wait_copies]
```

The SSD reads happen in parallel with the GPU's shared-expert work, and
finish before CMD3 needs the expert weights. This is the **biggest single
performance win in Flash-MoE** and the reason we keep the pthread pool
persistent — we cannot afford pthread_create() per layer (~ms per call,
60 layers/token, 10 tokens/s = 600+ creates/s).

## Why two sets, not one

Between layers, set A is **on the GPU** being read by compute kernels.
Set B is **on the I/O side** being filled by pread() for the *next* layer.
At each layer boundary `staging_swap_sets()` exchanges the pointers — what
was staging becomes active, what was active becomes the new staging target.

For v0.1, we use only set A (single-set sync mode). v0.2 enables cross-layer
double buffering by adding speculative-routing prediction so we know which
experts the *next* layer will need before this layer finishes.

## What we left out of v0.1 (intentional)

- LZ4 expert compression (Flash-MoE has it; defer to v0.2)
- 2-bit experts (4-bit only — tool calling requires 4-bit anyway)
- `F_NOCACHE` tiered I/O (the upstream author disabled it — page cache wins)
- Expert prediction / speculative routing (v0.4)
- `compression_decode_buffer` (macOS-specific; replace with `liblz4` in v0.2)

## What's still TODO in v0.1

The control-flow scaffold compiles and exercises the SSD → GPU pipeline.
The actual numerical kernels (per-layer attention, expert forward, RoPE,
softmax, RMSNorm, LM head) are stubs in this repository — these are
Phase 3 work and port directly from Flash-MoE's `shaders.metal` to GLSL.

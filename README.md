# whai-moe — Flash-MoE for Linux

A pure C + Vulkan inference engine that runs **Qwen3.5-397B-A17B** on Linux,
streaming experts from NVMe in real time. A CUDA fast path is planned for
NVIDIA GPUs. v0.1 targets a single consumer machine — no cloud, no dependencies
beyond libc, Vulkan, and pthread.

> **whai** (te reo Māori): _to follow, to pursue, to chase a path_.
> This project follows the path Flash-MoE opened.

## Whakamana — Attribution

This port stands on the work of **Dan Woods** (CVS Health), who built the
original [Flash-MoE](https://github.com/danveloper/flash-moe) for Apple
Silicon Metal. The architecture — SSD streaming, parallel pread per token,
mmap-as-GPU-buffer, MoE expert layout, deferred command buffers — is his.
MIT license is preserved; see `LICENSE`.

Built by **Clint Dearlove** — AW3 Tech / Te Kawa Consultancy Ltd
Bay of Islands, Aotearoa New Zealand
On sovereignty principles: local-first, no cloud, no telemetry.

## Why this exists

Flash-MoE proved that **397B parameter inference works on consumer hardware**
when SSD bandwidth replaces GPU VRAM for the cold weights. It was Mac-only
(Metal + Apple unified memory).

`whai-moe` makes the same idea available to every Linux user with:
- a PCIe Gen 4 NVMe (or faster),
- a GPU with Vulkan 1.2+,
- ~220 GB of free disk.

That includes **AMD, Intel Arc, and NVIDIA** GPUs. The Linux port has one
significant architectural addition: a host-coherent → device-local
**VkBuffer staging pool**, pre-allocated once at session start, replacing
the macOS unified-memory `mmap → MTLBuffer` zero-copy trick.

## Architecture (v0.1)

```
SSD (packed_experts/layer_XX.bin × 60)
        │
        │  4 × pthread pread()  (NUM_IO_THREADS persistent pool)
        ▼
host-coherent VkBuffer × 2 sets × MAX_K slots  (persistently mapped)
        │
        │  vkCmdCopyBuffer  (one submit per slot, async with GPU compute)
        ▼
device-local VkBuffer  ──►  compute shaders (moe_matmul, dequant_q4, ...)
```

Per layer, after routing decides K experts:

1. `expert_load_start()` — fires pread() on 4 background workers
2. GPU runs shared-expert / next-layer overlap work
3. `expert_load_finish()` — joins pread, submits vkCmdCopyBuffer, waits
4. CMD3 runs the K expert forwards on the device-local buffers

Two sets of slots (`active` / `staging`) ping-pong each layer for
async overlap of SSD reads with GPU compute.

## Hardware tested

| Machine | GPU | VRAM | NVMe | Status |
|---|---|---|---|---|
| ASUS TUF A16 | RTX 5050 Laptop | 8 GB GDDR7 | WD SN5000S Gen 4 (~7.3 GB/s) | v0.1 dev |

## Build

```bash
sudo apt install libvulkan-dev vulkan-tools glslang-tools liburing-dev
make
```

## Run (when model weights are extracted)

```bash
./scripts/download_model.sh           # downloads + extracts Qwen3.5-397B-A17B
./vulkan_infer/infer --model ~/models/qwen35-397b --prompt "Kia ora" --tokens 50
```

## Project layout

```
whai-moe/
├── vulkan_infer/        Vulkan backend (the default)
│   ├── infer.c           main + token generation loop
│   ├── vulkan_ctx.[ch]   Vulkan init + staging buffer pool
│   ├── io_pool.[ch]      pthread parallel-pread pool
│   ├── expert_stream.[ch] SSD → host → device pipeline
│   ├── weights.[ch]      mmap'd non-expert weights
│   ├── whai_config.h     model constants
│   ├── whai_types.h      core struct definitions (the seams)
│   └── shaders/          GLSL compute kernels (compiled to SPIR-V)
├── cuda_infer/          CUDA fast path (Phase 3)
├── scripts/             weight extraction + packing + benchmark + download
├── tests/               tokenizer + dequant + inference smoke tests
├── docs/                ARCHITECTURE / BENCHMARKS / HARDWARE
└── results.tsv          experiment log
```

## Roadmap

- **v0.1** — Vulkan backend, K=4 4-bit experts, async pread overlap, smoke test
- **v0.2** — CUDA fast path, LZ4 expert compression, 2-bit support
- **v0.3** — Tool calling with strict JSON
- **v0.4** — Speculative expert routing + temporal expert prediction

## License

MIT. Build on it.

🌿 Kia ora.

/*
 * io_pool_cuda.h — forwarding header for the persistent pthread pread() pool.
 *
 * The pool is reused 1:1 from the Vulkan backend — no CUDA-specific changes
 * are needed (it just calls pread() into a host buffer). The CUDA pipeline
 * differs in what happens AFTER the pread: cudaMemcpyAsync H2D into a
 * device-side staging buffer on the transfer_stream, instead of
 * vkCmdCopyBuffer.
 *
 * The actual implementation lives at ../vulkan_infer/io_pool.c and is
 * compiled directly into the CUDA binary via this Makefile.
 */

#ifndef WHAI_IO_POOL_CUDA_H
#define WHAI_IO_POOL_CUDA_H

/* C linkage for the pthread pool when called from infer.cu (C++). */
#ifdef __cplusplus
extern "C" {
#endif

#include "../vulkan_infer/io_pool.h"

#ifdef __cplusplus
}
#endif

#endif /* WHAI_IO_POOL_CUDA_H */

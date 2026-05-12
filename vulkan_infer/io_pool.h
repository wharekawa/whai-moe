/*
 * io_pool.h — Persistent pthread pool for parallel expert pread()
 *
 * Ported from Flash-MoE metal_infer/infer.m (Dan Woods, MIT).
 * GCD dispatch_group replaced with pthread cond_broadcast pattern,
 * which Flash-MoE itself already provides as a portable fallback.
 */

#ifndef WHAI_IO_POOL_H
#define WHAI_IO_POOL_H

#include "whai_types.h"

/* Lifecycle */
int  io_pool_init(IOPool *pool);
void io_pool_shutdown(IOPool *pool);

/* Synchronous: dispatch K tasks, block until all complete.
 * Returns number of tasks that read the full expected size. */
int  io_pool_dispatch(IOPool *pool, IOTask *tasks, int num_tasks);

/* Asynchronous: fire-and-return, then wait separately.
 * Use this to overlap pread() with GPU compute. */
int  io_pool_start(IOPool *pool, IOTask *tasks, int num_tasks);
int  io_pool_wait(IOPool *pool);

#endif /* WHAI_IO_POOL_H */

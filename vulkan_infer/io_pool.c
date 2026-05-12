/*
 * io_pool.c — pthread pool implementation
 *
 * Design: workers idle on `work_ready` cond. Dispatch increments `generation`
 * and broadcasts. Each worker processes a stride of the task array. The main
 * thread either blocks on `work_done` (sync) or returns immediately (async)
 * and joins later via io_pool_wait().
 *
 * Ported from Flash-MoE metal_infer/infer.m io_pool_worker pattern.
 */

#define _GNU_SOURCE
#include "io_pool.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void *io_pool_worker(void *arg) {
    /* arg packs (pool*, thread_id) — but since IOPool is process-global in
     * Flash-MoE we keep that simple shape: pass thread_id via low bits and
     * pool* via static. Cleaner: pack into a small struct. */
    struct worker_arg { IOPool *pool; int tid; } *wa = arg;
    IOPool *pool = wa->pool;
    int tid = wa->tid;

    int my_gen = 0;
    pthread_mutex_lock(&pool->mutex);
    while (1) {
        while (pool->generation == my_gen && !pool->shutdown)
            pthread_cond_wait(&pool->work_ready, &pool->mutex);
        if (pool->shutdown) break;
        my_gen = pool->generation;

        int       num_tasks = pool->num_tasks;
        IOTask   *tasks     = pool->tasks;
        pthread_mutex_unlock(&pool->mutex);

        /* Stride: thread tid handles tasks tid, tid+NUM_IO_THREADS, ... */
        for (int i = tid; i < num_tasks; i += NUM_IO_THREADS) {
            IOTask *t = &tasks[i];
            ssize_t total = 0;
            while (total < (ssize_t)t->size) {
                ssize_t n = pread(t->fd, (char *)t->dst + total,
                                  t->size - total, t->offset + total);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                total += n;
            }
            t->result = total;
        }

        pthread_mutex_lock(&pool->mutex);
        pool->tasks_completed++;
        if (pool->tasks_completed == NUM_IO_THREADS)
            pthread_cond_signal(&pool->work_done);
    }
    pthread_mutex_unlock(&pool->mutex);
    free(wa);
    return NULL;
}

int io_pool_init(IOPool *pool) {
    if (pool->initialised) return 0;
    memset(pool, 0, sizeof(*pool));
    pthread_mutex_init(&pool->mutex, NULL);
    pthread_cond_init(&pool->work_ready, NULL);
    pthread_cond_init(&pool->work_done, NULL);
    for (int i = 0; i < NUM_IO_THREADS; i++) {
        struct worker_arg { IOPool *p; int t; } *wa = malloc(sizeof(*wa));
        wa->p = pool; wa->t = i;
        if (pthread_create(&pool->threads[i], NULL, io_pool_worker, wa) != 0) {
            fprintf(stderr, "io_pool: pthread_create failed: %s\n", strerror(errno));
            return -1;
        }
    }
    pool->initialised = 1;
    return 0;
}

int io_pool_start(IOPool *pool, IOTask *tasks, int num_tasks) {
    if (!pool->initialised || num_tasks == 0) return 0;
    pthread_mutex_lock(&pool->mutex);
    pool->tasks           = tasks;
    pool->num_tasks       = num_tasks;
    pool->tasks_completed = 0;
    pool->async           = 1;
    pool->generation++;
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);
    return num_tasks;
}

int io_pool_wait(IOPool *pool) {
    if (!pool->initialised) return 0;
    pthread_mutex_lock(&pool->mutex);
    while (pool->tasks_completed < NUM_IO_THREADS)
        pthread_cond_wait(&pool->work_done, &pool->mutex);
    int loaded = 0;
    for (int i = 0; i < pool->num_tasks; i++) {
        if (pool->tasks[i].result == (ssize_t)pool->tasks[i].size) loaded++;
    }
    pool->async = 0;
    pthread_mutex_unlock(&pool->mutex);
    return loaded;
}

int io_pool_dispatch(IOPool *pool, IOTask *tasks, int num_tasks) {
    io_pool_start(pool, tasks, num_tasks);
    return io_pool_wait(pool);
}

void io_pool_shutdown(IOPool *pool) {
    if (!pool->initialised) return;
    pthread_mutex_lock(&pool->mutex);
    pool->shutdown = 1;
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);
    for (int i = 0; i < NUM_IO_THREADS; i++)
        pthread_join(pool->threads[i], NULL);
    pthread_mutex_destroy(&pool->mutex);
    pthread_cond_destroy(&pool->work_ready);
    pthread_cond_destroy(&pool->work_done);
    pool->initialised = 0;
}

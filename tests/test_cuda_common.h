/*
 * test_cuda_common.h — shared helpers for CUDA-side tests.
 */

#ifndef WHAI_TEST_CUDA_COMMON_H
#define WHAI_TEST_CUDA_COMMON_H

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define EXIT_SKIP 77

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error %d at %s:%d (%s): %s\n",                 \
                _e, __FILE__, __LINE__, #call, cudaGetErrorString(_e));      \
        return 1;                                                            \
    }                                                                        \
} while (0)

static int g_passed = 0;
static int g_failed = 0;

static inline void check_near(float got, float want, float tol, const char *what) {
    if (fabsf(got - want) <= tol) { g_passed++; }
    else { g_failed++; fprintf(stderr, "FAIL %s: got %.7f want %.7f Δ=%.2e\n",
                                  what, got, want, fabsf(got - want)); }
}

static inline int cuda_test_finish(void) {
    fprintf(stderr, "\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}

/* Quick "is there a GPU at all" gate. Returns 0 on success, EXIT_SKIP otherwise. */
static inline int cuda_test_init_or_skip(void) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        fprintf(stderr, "SKIP: no CUDA device available (%s)\n", cudaGetErrorString(e));
        return EXIT_SKIP;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        fprintf(stderr, "device 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    }
    return 0;
}

#endif /* WHAI_TEST_CUDA_COMMON_H */

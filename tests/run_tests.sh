#!/usr/bin/env bash
# run_tests.sh — build + run the whai-moe test suite.
#
# Each test_X.c links against the minimum set of object files needed.
# No -lvulkan unless the test actually exercises Vulkan APIs.

set -e

cd "$(dirname "$0")"
SRC_DIR="../vulkan_infer"
BUILD_DIR="./build"
mkdir -p "$BUILD_DIR"

CFLAGS="-std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -O2 -I$SRC_DIR"

pass=0
fail=0

run_test() {
    local name="$1"; shift
    echo "── $name ──────────────────────────────"
    if "$@"; then
        echo "  ✓ $name"
        pass=$((pass + 1))
    else
        echo "  ✗ $name"
        fail=$((fail + 1))
    fi
    echo
}

# ────────────────────────────────────────────────────────────────────
# test_manifest — JSON parser + manifest loader (no Vulkan link)
# ────────────────────────────────────────────────────────────────────
echo "Building test_manifest..."
gcc $CFLAGS \
    "$SRC_DIR/whai_json.c" \
    "$SRC_DIR/manifest.c" \
    test_manifest.c \
    -o "$BUILD_DIR/test_manifest" -lpthread

run_test "test_manifest" "$BUILD_DIR/test_manifest"

# ────────────────────────────────────────────────────────────────────
# test_kernels — CPU arithmetic kernels (no Vulkan link)
# ────────────────────────────────────────────────────────────────────
echo "Building test_kernels..."
gcc $CFLAGS \
    "$SRC_DIR/whai_json.c" \
    "$SRC_DIR/manifest.c" \
    "$SRC_DIR/kernels.c" \
    test_kernels.c \
    -o "$BUILD_DIR/test_kernels" -lpthread -lm

run_test "test_kernels" "$BUILD_DIR/test_kernels"

# ────────────────────────────────────────────────────────────────────
# test_linear_attn — GatedDeltaNet CPU primitives (no Vulkan)
# ────────────────────────────────────────────────────────────────────
echo "Building test_linear_attn..."
gcc $CFLAGS \
    "$SRC_DIR/whai_json.c" \
    "$SRC_DIR/manifest.c" \
    "$SRC_DIR/kernels.c" \
    test_linear_attn.c \
    -o "$BUILD_DIR/test_linear_attn" -lpthread -lm

run_test "test_linear_attn" "$BUILD_DIR/test_linear_attn"

# ────────────────────────────────────────────────────────────────────
# test_full_attn — full multi-head attention CPU primitives (no Vulkan)
# ────────────────────────────────────────────────────────────────────
echo "Building test_full_attn..."
gcc $CFLAGS \
    "$SRC_DIR/whai_json.c" \
    "$SRC_DIR/manifest.c" \
    "$SRC_DIR/kernels.c" \
    test_full_attn.c \
    -o "$BUILD_DIR/test_full_attn" -lpthread -lm

run_test "test_full_attn" "$BUILD_DIR/test_full_attn"

# ────────────────────────────────────────────────────────────────────
# test_dequant_gpu — runs shaders/dequant_q4.comp on actual Vulkan GPU
# Skips (exit 77) if no Vulkan device is available.
# ────────────────────────────────────────────────────────────────────
run_gpu_test() {
    local name="$1"
    local spv="$2"
    local src="$3"

    if [ ! -f "$spv" ]; then
        echo "  ⊘ $name (skipped — $spv missing; run 'make -C vulkan_infer shaders')"
        echo
        return
    fi

    echo "Building $name..."
    gcc $CFLAGS \
        "$SRC_DIR/vulkan_ctx.c" \
        "$SRC_DIR/vk_kernel.c" \
        "$src" \
        -o "$BUILD_DIR/$name" -lvulkan -lpthread -lm

    set +e
    "$BUILD_DIR/$name" "$spv"
    rc=$?
    set -e
    case $rc in
        0)  echo "  ✓ $name"; pass=$((pass+1)) ;;
        77) echo "  ⊘ $name (skipped — no Vulkan device)" ;;
        *)  echo "  ✗ $name"; fail=$((fail+1)) ;;
    esac
    echo
}

# ────────────────────────────────────────────────────────────────────
# GPU tests (skip on no-Vulkan)
# ────────────────────────────────────────────────────────────────────
run_gpu_test "test_dequant_gpu"    "$SRC_DIR/shaders/dequant_q4.spv"  "test_dequant_gpu.c"
run_gpu_test "test_moe_matmul_gpu" "$SRC_DIR/shaders/moe_matmul.spv"  "test_moe_matmul_gpu.c"
run_gpu_test "test_lm_head_gpu"    "$SRC_DIR/shaders/moe_matmul.spv"  "test_lm_head_gpu.c"

# ────────────────────────────────────────────────────────────────────
# CUDA tests — build with nvcc if available, otherwise skip cleanly.
# ────────────────────────────────────────────────────────────────────
NVCC="${NVCC:-/usr/local/cuda-12.8/bin/nvcc}"
if [ -x "$NVCC" ]; then
    CUDA_INC="-I../cuda_infer -I../cuda_infer/kernels -I../vulkan_infer"
    NVCCFLAGS="-arch=sm_120 -std=c++17 --use_fast_math -O3 $CUDA_INC"

    run_cuda_test() {
        local name="$1"; shift
        local src="$1"; shift
        local extras="$@"
        echo "Building $name (nvcc)..."
        "$NVCC" $NVCCFLAGS \
            $extras \
            "$src" \
            -o "$BUILD_DIR/$name" -lcudart -lpthread -lm 2>&1 | grep -v "stringop-truncation" | tail -10

        set +e
        "$BUILD_DIR/$name"
        rc=$?
        set -e
        case $rc in
            0)  echo "  ✓ $name"; pass=$((pass+1)) ;;
            77) echo "  ⊘ $name (skipped — no CUDA device)" ;;
            *)  echo "  ✗ $name"; fail=$((fail+1)) ;;
        esac
        echo
    }

    run_cuda_test "test_cuda_dequant" "test_cuda_dequant.cu"
    run_cuda_test "test_cuda_matmul"  "test_cuda_matmul.cu"
    # The expert test also needs cuda_ctx.cu compiled in:
    run_cuda_test "test_cuda_expert" "test_cuda_expert.cu" "../cuda_infer/cuda_ctx.cu"
else
    echo "  ⊘ CUDA tests skipped — nvcc not found at $NVCC"
    echo
fi

# ────────────────────────────────────────────────────────────────────
# test_expert_gpu — full SSD→dequant→3-matmul+silu pipeline.
# Builds with expert_forward.c so it links extra modules.
# ────────────────────────────────────────────────────────────────────
if [ ! -f "$SRC_DIR/shaders/dequant_q4.spv" ] || \
   [ ! -f "$SRC_DIR/shaders/moe_matmul.spv" ] || \
   [ ! -f "$SRC_DIR/shaders/silu_mul.spv" ]; then
    echo "  ⊘ test_expert_gpu (skipped — one or more shaders missing)"
    echo
else
    echo "Building test_expert_gpu..."
    gcc $CFLAGS \
        "$SRC_DIR/vulkan_ctx.c" \
        "$SRC_DIR/vk_kernel.c" \
        "$SRC_DIR/expert_forward.c" \
        test_expert_gpu.c \
        -o "$BUILD_DIR/test_expert_gpu" -lvulkan -lpthread -lm

    set +e
    "$BUILD_DIR/test_expert_gpu" "$SRC_DIR/shaders"
    rc=$?
    set -e
    case $rc in
        0)  echo "  ✓ test_expert_gpu"; pass=$((pass+1)) ;;
        77) echo "  ⊘ test_expert_gpu (skipped — no Vulkan device)" ;;
        *)  echo "  ✗ test_expert_gpu"; fail=$((fail+1)) ;;
    esac
    echo
fi

# ────────────────────────────────────────────────────────────────────
# Summary
# ────────────────────────────────────────────────────────────────────
echo "════════════════════════════════════════"
echo "  PASSED: $pass"
echo "  FAILED: $fail"
echo "════════════════════════════════════════"
[ "$fail" -eq 0 ]

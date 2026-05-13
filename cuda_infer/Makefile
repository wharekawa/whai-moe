# whai-moe / cuda_infer Makefile
#
# Target: NVIDIA Blackwell (compute capability 12.0, sm_120) — RTX 50 series.
# Requires CUDA Toolkit 12.8 or newer (CUDA 12.0 cannot target sm_120).
#
# Build:  make              — compiles infer (CUDA)
# Debug:  make DEBUG=1
# Clean:  make clean
# Check:  make check-tools  — verify nvcc + sm_120 support before building
#
# io_pool: the pthread expert-pread pool is reused 1:1 from ../vulkan_infer/.
# io_pool_cuda.h is a forwarding header; io_pool.c is compiled directly.

NVCC      ?= nvcc
ARCH      ?= sm_120
STD       ?= c++17

NVCCFLAGS_BASE = -arch=$(ARCH) -std=$(STD) --use_fast_math -Xcompiler -Wall \
                 -Xcompiler -pthread \
                 -I. -Ikernels -I../vulkan_infer
NVCCFLAGS_REL  = -O3 -DNDEBUG
NVCCFLAGS_DBG  = -O0 -G -lineinfo -DDEBUG

ifeq ($(DEBUG),1)
  NVCCFLAGS = $(NVCCFLAGS_BASE) $(NVCCFLAGS_DBG)
else
  NVCCFLAGS = $(NVCCFLAGS_BASE) $(NVCCFLAGS_REL)
endif

LDFLAGS  = -lcudart -lpthread -lm

# Sources
CU_SRCS   = infer.cu cuda_ctx.cu
CU_OBJS   = $(CU_SRCS:.cu=.o)

# Reused from vulkan_infer (compiled as plain C, no CUDA dependency)
VULKAN_C_SRCS = ../vulkan_infer/io_pool.c \
                ../vulkan_infer/whai_json.c \
                ../vulkan_infer/manifest.c \
                ../vulkan_infer/kernels.c
VULKAN_C_OBJS = $(notdir $(VULKAN_C_SRCS:.c=.o))

BIN = infer

.PHONY: all clean check-tools

all: check-tools $(BIN)

check-tools:
	@command -v $(NVCC) >/dev/null || { \
	    echo "ERROR: $(NVCC) not found."; \
	    echo "Install CUDA 12.8+ from https://developer.nvidia.com/cuda-downloads"; \
	    exit 1; }
	@$(NVCC) --version | grep -q "release 12\.\([89]\|[1-9][0-9]\)\|release 1[3-9]" || { \
	    echo "ERROR: nvcc found but version is too old."; \
	    $(NVCC) --version | tail -1; \
	    echo "sm_120 (Blackwell) requires CUDA Toolkit 12.8 or newer."; \
	    exit 1; }
	@echo "[cuda] toolkit OK: $$($(NVCC) --version | tail -1)"
	@echo "[cuda] target arch: $(ARCH)"

$(BIN): $(CU_OBJS) $(VULKAN_C_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $(CU_OBJS) $(VULKAN_C_OBJS) $(LDFLAGS)

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Vulkan-side C sources: compile with host compiler via -Xcompiler, no CUDA needed
io_pool.o: ../vulkan_infer/io_pool.c
	$(NVCC) $(NVCCFLAGS) -x c -c $< -o $@

whai_json.o: ../vulkan_infer/whai_json.c
	$(NVCC) $(NVCCFLAGS) -x c -c $< -o $@

manifest.o: ../vulkan_infer/manifest.c
	$(NVCC) $(NVCCFLAGS) -x c -c $< -o $@

kernels.o: ../vulkan_infer/kernels.c
	$(NVCC) $(NVCCFLAGS) -x c -c $< -o $@

clean:
	rm -f $(CU_OBJS) $(VULKAN_C_OBJS) $(BIN)

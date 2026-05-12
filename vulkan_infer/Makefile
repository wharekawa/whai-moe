# whai-moe / vulkan_infer Makefile
#
# Build: `make`           — compiles infer binary + SPIR-V shaders
# Debug: `make DEBUG=1`   — -O0 -g, enables Vulkan validation layers at runtime
# Clean: `make clean`

CC          ?= gcc
CFLAGS_BASE  = -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -pthread
CFLAGS_REL   = -O2 -DNDEBUG
CFLAGS_DBG   = -O0 -g -DDEBUG
LDFLAGS_BASE = -lvulkan -lpthread -lm

ifeq ($(DEBUG),1)
  CFLAGS = $(CFLAGS_BASE) $(CFLAGS_DBG)
else
  CFLAGS = $(CFLAGS_BASE) $(CFLAGS_REL)
endif
LDFLAGS = $(LDFLAGS_BASE)

# Shader compiler auto-detect: prefer glslc (shaderc, faster + optimised),
# fall back to glslangValidator (which ships in apt:glslang-tools on Ubuntu).
ifeq ($(origin GLSLC), undefined)
  GLSLC := $(shell command -v glslc 2>/dev/null)
endif
ifeq ($(GLSLC),)
  GLSLC := $(shell command -v glslangValidator 2>/dev/null)
  GLSL_FLAGS := -V --target-env vulkan1.2
else
  GLSL_FLAGS := -O --target-env=vulkan1.2
endif

SRCS  = io_pool.c vulkan_ctx.c vk_kernel.c expert_stream.c expert_forward.c whai_json.c manifest.c kernels.c weights.c infer.c
OBJS  = $(SRCS:.c=.o)
DEPS  = $(SRCS:.c=.d)
BIN   = infer

SHADER_SRCS = $(wildcard shaders/*.comp)
SHADER_SPVS = $(SHADER_SRCS:.comp=.spv)

.PHONY: all shaders clean check-tools

all: check-tools $(BIN) shaders

check-tools:
	@command -v $(CC) >/dev/null || { echo "ERROR: $(CC) not found"; exit 1; }
	@[ -n "$(GLSLC)" ] || { echo "ERROR: no shader compiler (apt install glslang-tools or shaderc)"; exit 1; }
	@pkg-config --exists vulkan 2>/dev/null || \
	  [ -f /usr/include/vulkan/vulkan.h ] || \
	  { echo "ERROR: Vulkan headers missing (apt install libvulkan-dev)"; exit 1; }
	@echo "[build] shader compiler: $(GLSLC)"

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

shaders: $(SHADER_SPVS)

shaders/%.spv: shaders/%.comp
	$(GLSLC) $(GLSL_FLAGS) $< -o $@

clean:
	rm -f $(OBJS) $(DEPS) $(BIN) $(SHADER_SPVS)

-include $(DEPS)

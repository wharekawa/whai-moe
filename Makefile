# whai-moe top-level Makefile
#
# Targets:
#   make            — builds the default Vulkan backend
#   make vulkan     — explicit Vulkan build
#   make cuda       — CUDA fast path (Phase 3; nvcc required)
#   make test       — runs the test suite
#   make clean      — removes build artifacts

.PHONY: all vulkan cuda test bench clean

all: vulkan

vulkan:
	$(MAKE) -C vulkan_infer

cuda:
	$(MAKE) -C cuda_infer

test:
	@bash tests/run_tests.sh

bench:
	@bash scripts/benchmark.sh

clean:
	$(MAKE) -C vulkan_infer clean
	@if [ -f cuda_infer/Makefile ]; then $(MAKE) -C cuda_infer clean; fi

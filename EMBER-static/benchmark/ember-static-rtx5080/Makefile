NVCC ?= nvcc
CUDA_ARCH ?= sm_90
NVCC_FLAGS ?= -O3 -std=c++17
.PHONY: all clean
all: benchmark
benchmark: benchmark.cu
	$(NVCC) $(NVCC_FLAGS) -arch=$(CUDA_ARCH) $< -o $@
clean:
	rm -f benchmark

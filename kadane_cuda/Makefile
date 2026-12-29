# CUDA kernels for the NVIDIA L40S (Ada, sm_89). -fmad=false: no product is fused into an addition, so
# the float32 arithmetic is the CPU kernels'.
NVCC ?= $(firstword $(wildcard /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc) nvcc)
ARCH ?= sm_89
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -fmad=false --extended-lambda -lineinfo

all: build/libkadane_cuda.so build/bench

build/libkadane_cuda.so: api.cu launch.cuh kernels.cuh
	@mkdir -p build
	$(NVCC) $(FLAGS) -Xcompiler -fPIC -shared -o $@ api.cu

build/bench: bench.cu launch.cuh kernels.cuh
	@mkdir -p build
	$(NVCC) $(FLAGS) -o $@ bench.cu

clean:
	rm -rf build

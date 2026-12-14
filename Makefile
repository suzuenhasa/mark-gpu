NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: mark_gpu

mark_gpu: mark_gpu.cu
	$(NVCC) $(CXXFLAGS) mark_gpu.cu -o mark_gpu

clean:
	rm -f mark_gpu *.bin

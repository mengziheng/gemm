# Simple Makefile for GEMM benchmark (cuBLAS + custom kernels)

NVCC        ?= nvcc
TARGET      := gemm_bench

SRC_DIR     := src
INC_DIR     := include

SOURCES     := $(SRC_DIR)/main.cu \
               $(SRC_DIR)/gemm_kernels.cu

INCLUDES    := -I $(INC_DIR)

ARCH        ?= -arch=sm_90

CXXFLAGS    := -O3 $(ARCH) $(INCLUDES)
LIBS        := -lcublas

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(NVCC) $(CXXFLAGS) $^ -o $@ $(LIBS)

clean:
	rm -f $(TARGET)

.PHONY: all clean

# GEMM Benchmark (cuBLAS vs custom kernels)

This project benchmarks:

- cuBLAS `sgemm`
- A naive CUDA GEMM kernel
- A tiled CUDA GEMM kernel using shared memory

All matrices are stored in **column-major** format to match cuBLAS.

## Requirements

- Linux
- CUDA Toolkit (with `nvcc`)
- cuBLAS (comes with CUDA)

## Build

```bash
make
```

If your GPU architecture is not sm_70, override it:
```bash
make ARCH=-arch=sm_75
```

## Run
```bash
./gemm_bench [M N K] [iters]
```

Default: M = N = K = 1024, iters = 50

Example:
```bash
./gemm_bench 2048 2048 2048 30
```

The program will:
- Allocate matrices A (M x K), B (K x N), C (M x N)
- Initialize them with random values
- Compute a CPU reference GEMM

Benchmark:

- cuBLAS SGEMM
- Naive CUDA GEMM
- Tiled CUDA GEMM
- Report time and GFLOPS
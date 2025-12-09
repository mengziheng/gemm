#include "gemm_utils.h"
#include "gemm_kernels.cuh"

// ------------------------ cuBLAS GEMM ------------------------

// C = alpha * A * B + beta * C
// A: MxK, B: KxN, C: MxN, 列主序
void gemm_cublas(float* d_A,
                 float* d_B,
                 float* d_C,
                 int M, int N, int K,
                 float alpha,
                 float beta,
                 cublasHandle_t handle) {
    // cuBLAS 使用列主序，接口：C = alpha * op(A) * op(B) + beta * C
    // 我们直接用 op(A)=A, op(B)=B
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             M,    // rows of C
                             N,    // cols of C
                             K,    // shared dimension
                             &alpha,
                             d_A, M,   // A, lda = M
                             d_B, K,   // B, ldb = K
                             &beta,
                             d_C, M)); // C, ldc = M
}

// ------------------------ Naive GEMM kernel ------------------------

__global__ void naive_gemm_kernel(int M, int N, int K,
                                  float alpha,
                                  const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float beta,
                                  float* __restrict__ C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; // [0, M)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // [0, N)

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[idx_colmajor(row, k, M)]; // A(row, k)
            float b = B[idx_colmajor(k, col, K)]; // B(k, col)
            sum += a * b;
        }
        int idx = idx_colmajor(row, col, M);
        C[idx] = alpha * sum + beta * C[idx];
    }
}

void gemm_naive(float* d_A,
                float* d_B,
                float* d_C,
                int M, int N, int K,
                float alpha,
                float beta) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);

    naive_gemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    CHECK_CUDA(cudaGetLastError());
}

// ------------------------ Tiled GEMM kernel (shared memory) ------------------------

#ifndef TILE_SIZE
#define TILE_SIZE 32
#endif

__global__ void tiled_gemm_kernel(int M, int N, int K,
                                  float alpha,
                                  const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float beta,
                                  float* __restrict__ C) {
    // blockDim.x = blockDim.y = TILE_SIZE
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y; // 0..M-1
    int col = blockIdx.x * TILE_SIZE + threadIdx.x; // 0..N-1

    float value = 0.0f;

    // 分块遍历 K 维度
    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; ++t) {
        int kA = t * TILE_SIZE + threadIdx.x; // A 的列 (0..K-1)
        int kB = t * TILE_SIZE + threadIdx.y; // B 的行 (0..K-1)

        // 加载 A tile： A(row, kA)
        if (row < M && kA < K) {
            As[threadIdx.y][threadIdx.x] = A[idx_colmajor(row, kA, M)];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 加载 B tile： B(kB, col)
        if (kB < K && col < N) {
            Bs[threadIdx.y][threadIdx.x] = B[idx_colmajor(kB, col, K)];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // tile 内部计算
        for (int k = 0; k < TILE_SIZE; ++k) {
            value += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        int idx = idx_colmajor(row, col, M);
        C[idx] = alpha * value + beta * C[idx];
    }
}

void gemm_tiled(float* d_A,
                float* d_B,
                float* d_C,
                int M, int N, int K,
                float alpha,
                float beta) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);

    tiled_gemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    CHECK_CUDA(cudaGetLastError());
}

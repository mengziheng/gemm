#pragma once

#include <cublas_v2.h>

// 所有矩阵为列主序：
// A: M x K, leading dimension lda = M
// B: K x N, leading dimension ldb = K
// C: M x N, leading dimension ldc = M

// cuBLAS GEMM 封装： C = alpha * A * B + beta * C
void gemm_cublas(float* d_A,
                 float* d_B,
                 float* d_C,
                 int M, int N, int K,
                 float alpha,
                 float beta,
                 cublasHandle_t handle);

// naive CUDA GEMM kernel 封装
void gemm_naive(float* d_A,
                float* d_B,
                float* d_C,
                int M, int N, int K,
                float alpha,
                float beta);

// tiled shared-memory GEMM kernel 封装
void gemm_tiled(float* d_A,
                float* d_B,
                float* d_C,
                int M, int N, int K,
                float alpha,
                float beta);

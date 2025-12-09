#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <random>
#include <vector>

// --------------------------- Error checking ---------------------------

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _status = (call);                                          \
        if (_status != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA Error: %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_status));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

static inline const char* cublasGetErrorStringCustom(cublasStatus_t status) {
    switch (status) {
    case CUBLAS_STATUS_SUCCESS:
        return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
        return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
        return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
        return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
        return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
        return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
        return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
        return "CUBLAS_STATUS_INTERNAL_ERROR";
    default:
        return "CUBLAS_STATUS_UNKNOWN_ERROR";
    }
}

#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t _status = (call);                                       \
        if (_status != CUBLAS_STATUS_SUCCESS) {                                \
            fprintf(stderr, "cuBLAS Error: %s:%d: %s\n",                       \
                    __FILE__, __LINE__,                                       \
                    cublasGetErrorStringCustom(_status));                      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// --------------------------- GPU timer ---------------------------

struct GPUTimer {
    cudaEvent_t start;
    cudaEvent_t stop;

    GPUTimer() {
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
    }

    ~GPUTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void tic() {
        CHECK_CUDA(cudaEventRecord(start, 0));
    }

    float toc() {
        CHECK_CUDA(cudaEventRecord(stop, 0));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// --------------------------- Helpers ---------------------------

// 使用列主序：index(row, col, ld) = row + col * ld
static inline int __host__ __device__ idx_colmajor(int row, int col, int ld) {
    return row + col * ld;
}

// 填充 host 数组为随机数
inline void fill_random(std::vector<float>& v,
                        float low = -1.0f,
                        float high = 1.0f,
                        unsigned seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(low, high);
    for (auto& x : v) {
        x = dist(gen);
    }
}

// 计算 C_ref = alpha * A * B + beta * C0
// A: MxK, B: KxN, C: MxN, 全部列主序
inline void host_gemm_ref(const float* A,
                          const float* B,
                          const float* C0,
                          float* C,
                          int M, int N, int K,
                          float alpha,
                          float beta) {
    for (int col = 0; col < N; ++col) {
        for (int row = 0; row < M; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a = A[idx_colmajor(row, k, M)]; // A(row, k)
                float b = B[idx_colmajor(k, col, K)]; // B(k, col)
                sum += a * b;
            }
            float c0 = C0[idx_colmajor(row, col, M)];
            C[idx_colmajor(row, col, M)] = alpha * sum + beta * c0;
        }
    }
}

// 最大相对误差
inline float max_relative_error(const float* ref,
                                const float* test,
                                int n,
                                float eps = 1e-6f) {
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float denom = std::fabs(ref[i]) + eps;
        float err = std::fabs(ref[i] - test[i]) / denom;
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}
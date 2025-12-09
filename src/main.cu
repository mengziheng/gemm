#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "gemm_utils.h"
#include "gemm_kernels.cuh"

struct BenchResult {
    std::string name;
    float avg_ms;
    double gflops;
    float max_rel_err;
};

int main(int argc, char** argv) {
    int M = 1024;
    int N = 1024;
    int K = 1024;
    int iters = 50;

    if (argc >= 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    }
    if (argc >= 5) {
        iters = std::atoi(argv[4]);
    }

    std::cout << "GEMM benchmark (column-major)" << std::endl;
    std::cout << "Matrix sizes: M = " << M
              << ", N = " << N
              << ", K = " << K << std::endl;
    std::cout << "Iterations per kernel: " << iters << std::endl;

    float alpha = 1.0f;
    float beta  = 1.0f;

    int size_A = M * K;
    int size_B = K * N;
    int size_C = M * N;

    // Host buffers
    std::vector<float> h_A(size_A);
    std::vector<float> h_B(size_B);
    std::vector<float> h_C0(size_C);     // initial C
    std::vector<float> h_C_ref(size_C);  // CPU reference
    std::vector<float> h_C_out(size_C);  // GPU output

    fill_random(h_A, -1.0f, 1.0f, 42);
    fill_random(h_B, -1.0f, 1.0f, 123);
    fill_random(h_C0, -1.0f, 1.0f, 7);

    std::cout << "Computing CPU reference..." << std::flush;
    host_gemm_ref(h_A.data(), h_B.data(), h_C0.data(),
                  h_C_ref.data(), M, N, K, alpha, beta);
    std::cout << " done." << std::endl;

    // Device buffers
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK_CUDA(cudaMalloc(&d_A, size_A * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, size_B * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C, size_C * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(),
                          size_A * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(),
                          size_B * sizeof(float),
                          cudaMemcpyHostToDevice));

    // cuBLAS handle
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // 预热、计时结果容器
    std::vector<BenchResult> results;

    auto run_bench = [&](const std::string& name,
                         auto func_call) {
        // 每次跑前，把 C0 拷到 device C
        CHECK_CUDA(cudaMemcpy(d_C, h_C0.data(),
                              size_C * sizeof(float),
                              cudaMemcpyHostToDevice));

        // Warmup
        for (int i = 0; i < 5; ++i) {
            func_call();
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Timing
        GPUTimer timer;
        timer.tic();
        for (int i = 0; i < iters; ++i) {
            func_call();
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        float total_ms = timer.toc();
        float avg_ms = total_ms / iters;

        // 结果拷回 host
        CHECK_CUDA(cudaMemcpy(h_C_out.data(), d_C,
                              size_C * sizeof(float),
                              cudaMemcpyDeviceToHost));

        float max_err = max_relative_error(h_C_ref.data(),
                                           h_C_out.data(),
                                           size_C);

        double ops = 2.0 * static_cast<double>(M) *
                           static_cast<double>(N) *
                           static_cast<double>(K);
        double gflops = ops / (avg_ms * 1.0e6); // 1e9 / 1e3 = 1e6

        results.push_back({name, avg_ms, gflops, max_err});
    };

    std::cout << "Running cuBLAS SGEMM..." << std::endl;
    run_bench("cuBLAS",
              [&]() {
                  gemm_cublas(d_A, d_B, d_C,
                              M, N, K, alpha, beta, handle);
              });

    std::cout << "Running naive GEMM..." << std::endl;
    run_bench("naive",
              [&]() {
                  gemm_naive(d_A, d_B, d_C,
                             M, N, K, alpha, beta);
              });

    std::cout << "Running tiled GEMM..." << std::endl;
    run_bench("tiled",
              [&]() {
                  gemm_tiled(d_A, d_B, d_C,
                             M, N, K, alpha, beta);
              });

    // 打印结果
    std::cout << "\nResults (M=" << M
              << ", N=" << N
              << ", K=" << K
              << ", iters=" << iters << ")\n";

    std::cout << std::left
              << std::setw(10) << "Impl"
              << std::right
              << std::setw(15) << "Avg Time (ms)"
              << std::setw(15) << "GFLOPS"
              << std::setw(20) << "Max Rel Error"
              << "\n";

    std::cout << std::string(60, '-') << "\n";

    for (const auto& r : results) {
        std::cout << std::left
                  << std::setw(10) << r.name
                  << std::right
                  << std::setw(15) << std::fixed << std::setprecision(3) << r.avg_ms
                  << std::setw(15) << std::fixed << std::setprecision(2) << r.gflops
                  << std::setw(20) << std::scientific << std::setprecision(2) << r.max_rel_err
                  << "\n";
    }

    // 清理
    cublasDestroy(handle);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}

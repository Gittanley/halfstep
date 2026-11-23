// bench/attn_price.cu -- price attention's two GEMMs on the dp4a kernel that already exists.
//
// T9.5: attention is 251 ms of the 991 ms reference step, and bench/mathlab.py prices int8 q/k/v at
// 2.1e-05 nats, so the arithmetic is free and only the kernel is missing. Before writing one, measure
// what its two matmuls cost at the reference shapes. No new kernel: this includes gemm_dp4a.cu.
//
// Shapes per (batch element, head), ctx 512, head width 64:
//   Q @ K^T : M=512 tokens, N=512 tokens, K=64   <- dp4a's worst case, few k-steps
//   P @ V   : M=512 tokens, N=64,          K=512  <- dp4a's best case
// The reference step runs 8 layers x 8 batch elements x 8 heads = 512 of each per step.
//
// Build: nvcc -O3 -arch=native -DINTGEMM_NO_MAIN -I trainer/csrc -o _tmp/attn_price.exe
//            bench/attn_price.cu trainer/csrc/gemm_dp4a.cu
#define INTGEMM_NO_MAIN
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "../trainer/csrc/gemm_dp4a.cu"

// One GEMM launch, timed over `reps` launches so the per-launch cost is what the step pays.
static double loop_ms(int M, int N, int K, int reps)
{
    signed char *x = nullptr; signed char *w8 = nullptr; float *sx = nullptr, *gamma = nullptr;
    int *acc = nullptr;
    cudaMalloc(&x, (size_t)M * K);
    cudaMalloc(&w8, (size_t)N * K);
    cudaMalloc(&sx, M * sizeof(float));
    cudaMalloc(&gamma, N * sizeof(float));
    cudaMalloc(&acc, (size_t)M * N * sizeof(int));
    cudaMemset(x, 1, (size_t)M * K);
    cudaMemset(w8, 1, (size_t)N * K);
    cudaMemset(sx, 0, M * sizeof(float));
    cudaMemset(gamma, 0, N * sizeof(float));
    launch_fwd8(x, w8, sx, gamma, M, N, K, acc, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) launch_fwd8(x, w8, sx, gamma, M, N, K, acc, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaFree(x); cudaFree(w8); cudaFree(sx); cudaFree(gamma); cudaFree(acc);
    return (double)ms;
}

int main()
{
    const int T = 512, HD = 64, PER_STEP = 512;   // 8 layers x 8 batch x 8 heads
    const int reps = 64;                          // 64 launches per layer's worth of one GEMM
    struct S { const char *name; int M, N, K; } shapes[] = {
        {"qk", T, T, HD}, {"pv", T, HD, T}};
    printf("%-4s %5s %5s %5s %8s %10s %12s %10s\n",
           "gemm", "M", "N", "K", "ms/launch", "T-MAC/s", "step ms", "dense?");
    double step = 0;
    for (auto s : shapes) {
        double ms = loop_ms(s.M, s.N, s.K, reps) / reps;
        double macs = (double)s.M * s.N * s.K / 1e9;
        double step_ms = ms * PER_STEP;
        step += step_ms;
        printf("%-4s %5d %5d %5d %8.4f %10.3f %12.3f %10s\n",
               s.name, s.M, s.N, s.K, ms, macs / ms, step_ms, "dense");
    }
    // A causal kernel skips the upper triangle, so QK^T keeps ~0.5 of its tiles and PV ~0.5 of its
    // k-steps for the average row. This is the arithmetic bound the kernel would have to reach.
    printf("dense total              %12.3f ms\n", step);
    printf("causal-adjusted (x0.55)  %12.3f ms\n", step * 0.55);
    return 0;
}

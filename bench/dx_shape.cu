// bench/dx_shape.cu -- the integer activation gradient at the transformer's real shapes.
// Same question as fwd_shape.cu: a rate measured on one large shape says nothing about K=512.
#define INTGEMM_NO_MAIN
#include <cstdio>
#include <cuda_runtime.h>

#include "../trainer/csrc/gemm_dx.cu"

static void run(int M, int N, int K, float *ms_out)
{
    // per-shape allocation: one static buffer sized by the first shape overran on the larger ones
    signed char *dO; unsigned char *dC; float *dS, *out; int *acc;
    cudaMalloc(&dO, (size_t)M * K);
    cudaMalloc(&dC, (size_t)N * (K / 4));
    cudaMalloc(&dS, M * sizeof(float));
    cudaMalloc(&acc, (size_t)M * N * sizeof(int));
    cudaMalloc(&out, (size_t)M * N * sizeof(float));   // the epilogue always writes it
    cudaMemset(dO, 1, (size_t)M * K);
    cudaMemset(dC, 1, (size_t)N * (K / 4));
    launch_dx(dO, dC, dS, M, N, K, acc, out);
    cudaDeviceSynchronize();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    launch_dx(dO, dC, dS, M, N, K, acc, out);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(ms_out, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    if (cudaGetLastError() != cudaSuccess) { printf("kernel error"); exit(1); }
    cudaFree(dO); cudaFree(dC); cudaFree(dS); cudaFree(acc); cudaFree(out);
}

int main()
{
    struct S { const char *name; int N, K; } shapes[] = {
        {"proj", 512, 512}, {"qkv", 512, 1536}, {"w1", 512, 2048}, {"w2", 2048, 512}};
    const int T = 4096;
    printf("%-6s %5s %5s %9s %12s\n", "shape", "N", "K", "ms", "T-MAC/s");
    double sum = 0;
    for (auto s : shapes) {
        float ms;
        run(T, s.N, s.K, &ms);
        double macs = (double)T * s.N * s.K / 1e9;
        sum += ms;
        printf("%-6s %5d %5d %9.3f %12.3f\n", s.name, s.N, s.K, ms, macs / ms);
    }
    printf("dX total %.3f ms\n", sum);
    return 0;
}

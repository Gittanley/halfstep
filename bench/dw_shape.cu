// bench/dw_shape.cu -- the fp32 weight gradient (the adopted hybrid's wgrad) at real shapes.
// dW = dOut(T,M)^T * act(T,N) -> (M,N). M is the output width, N the input width.
#define GEMM_DW_F32_NO_MAIN
#include <cstdio>
#include <cuda_runtime.h>

#include "../trainer/csrc/gemm_dw_f32.cu"

static void run(int M, int N, int T, float *ms_out)
{
    float *a, *b, *o;
    cudaMalloc(&a, (size_t)T * M * sizeof(float));
    cudaMalloc(&b, (size_t)T * N * sizeof(float));
    cudaMalloc(&o, (size_t)M * N * sizeof(float));
    cudaMemset(a, 0, (size_t)T * M * sizeof(float));
    cudaMemset(b, 0, (size_t)T * N * sizeof(float));
    launch_dw_f32_v2(a, b, M, N, T, o);
    cudaDeviceSynchronize();
    cudaEvent_t x, y; cudaEventCreate(&x); cudaEventCreate(&y);
    cudaEventRecord(x);
    launch_dw_f32_v2(a, b, M, N, T, o);
    cudaEventRecord(y);
    cudaEventSynchronize(y);
    cudaEventElapsedTime(ms_out, x, y);
    cudaEventDestroy(x); cudaEventDestroy(y);
    if (cudaGetLastError() != cudaSuccess) { printf("kernel error"); exit(1); }
    cudaFree(a); cudaFree(b); cudaFree(o);
}

int main()
{
    struct S { const char *name; int M, N; } shapes[] = {
        {"proj", 512, 512}, {"qkv", 1536, 512}, {"w1", 2048, 512}, {"w2", 512, 2048}};
    const int T = 4096;
    printf("%-6s %5s %5s %9s %12s\n", "shape", "M", "N", "ms", "T-MAC/s");
    double sum = 0;
    for (auto s : shapes) {
        float ms;
        run(s.M, s.N, T, &ms);
        double macs = (double)T * s.M * s.N / 1e9;
        sum += ms;
        printf("%-6s %5d %5d %9.3f %12.3f\n", s.name, s.M, s.N, ms, macs / ms);
    }
    printf("dW total %.3f ms\n", sum);
    return 0;
}

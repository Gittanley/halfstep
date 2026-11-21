// bench/fwd_shape.cu -- the dp4a forward GEMM at the transformer's real shapes, device-resident.
//
// The 4.13 T-MAC/s headline was measured on one large square shape. The step multiplies
// (T=4096 tokens) x (K=512) by four weight shapes, and a GEMM kernel's rate is a function of the
// shape: K=512 gives only four k-blocks, so staging and syncthreads stop being amortised. This
// bench reports the rate per real shape, plus the staging-only floor (-DNO_COMPUTE build) so the
// compute and the overhead can be told apart.
//
// Build: nvcc -O3 -arch=native -DINTGEMM_NO_MAIN -I trainer/csrc -o fwd_shape.exe
//            bench/fwd_shape.cu trainer/csrc/gemm_dp4a.cu
#define INTGEMM_NO_MAIN
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "../trainer/csrc/gemm_dp4a.cu"

static double median_ms(void (*run)(int, int, int, float *), int M, int N, int K, int reps)
{
    float ms;
    std::vector<double> v;
    for (int r = 0; r < reps; r++) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        run(M, N, K, &ms);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        v.push_back((double)ms);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void run_shape(int M, int N, int K, float *out_ms)
{
    static signed char *x = nullptr; static unsigned char *codes = nullptr;
    static float *sx = nullptr, *gamma = nullptr;
    static int *acc = nullptr;
    static int lastK = -1;
    if (!x) {
        cudaMalloc(&x, (size_t)M * K);
        cudaMalloc(&codes, (size_t)N * (K / 4));
        cudaMalloc(&sx, M * sizeof(float));
        cudaMalloc(&gamma, N * sizeof(float));
        cudaMalloc(&acc, (size_t)M * N * sizeof(int));
        cudaMemset(x, 1, (size_t)M * K);
        cudaMemset(codes, 1, (size_t)N * (K / 4));   // code 1 == weight 0
        lastK = K;
    }
    (void)lastK;
    launch_fwd(x, codes, sx, gamma, M, N, K, acc, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    launch_fwd(x, codes, sx, gamma, M, N, K, acc, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(out_ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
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
        run_shape(T, s.N, s.K, &ms);
        double macs = (double)T * s.N * s.K / 1e9;
        sum += ms;
        printf("%-6s %5d %5d %9.3f %12.3f\n", s.name, s.N, s.K, ms, macs / ms);
    }
    printf("forward total %.3f ms\n", sum);
    return 0;
}

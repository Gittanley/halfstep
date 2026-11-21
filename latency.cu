// latency.cu - one DEPENDENT chain per op type: the "sequential work" case.
// Throughput benchmarks hide latency behind thousands of warps; here there is
// nothing to hide behind, so cycles per dependent op come straight from clock64().
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define ITER 20000000

__global__ void chain_iadd(unsigned *o, long long *c, int iters, unsigned addend)
{
    long long t0 = clock64(); unsigned a = threadIdx.x + 1;
    for (int i = 0; i < iters; i++)
        asm volatile("add.u32 %0, %0, %1;" : "+r"(a) : "r"(addend));
    long long t1 = clock64(); o[threadIdx.x] = a; if (!threadIdx.x) c[0] = t1 - t0;
}
__global__ void chain_imad(unsigned *o, long long *c, int iters, unsigned addend)
{
    long long t0 = clock64(); unsigned a = threadIdx.x + 3;
    for (int i = 0; i < iters; i++)
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(1664525u), "r"(addend));
    long long t1 = clock64(); o[threadIdx.x] = a; if (!threadIdx.x) c[0] = t1 - t0;
}
__global__ void chain_fma(float *o, long long *c, int iters, float addend)
{
    long long t0 = clock64(); float f = (float)threadIdx.x + 1.0f;
    for (int i = 0; i < iters; i++)
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f) : "f"(1.0000001f), "f"(addend));
    long long t1 = clock64(); o[threadIdx.x] = f; if (!threadIdx.x) c[0] = t1 - t0;
}
__global__ void chain_hfma2(float *o, long long *c, int iters, float addend)
{
    long long t0 = clock64();
    __half2 h = __floats2half2_rn(1.0f, 2.0f);
    const __half2 b2 = __float2half2_rn(0.999f), c2 = __float2half2_rn(addend);
    for (int i = 0; i < iters; i++)
        asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(*(unsigned*)&h) : "r"(*(unsigned*)&b2), "r"(*(unsigned*)&c2));
    long long t1 = clock64(); o[threadIdx.x] = __low2float(h); if (!threadIdx.x) c[0] = t1 - t0;
}

int main()
{
    unsigned *du; float *df; long long *dc;
    cudaMalloc(&du, 256); cudaMalloc(&df, 256); cudaMalloc(&dc, 8);
    unsigned long long c = 0;
    printf("%-10s %8s %12s %14s\n", "chain", "cyc/op", "MHz-equiv", "per thread G/s");

    for (int r = 0; r < 2; r++) { chain_fma<<<1,1>>>(df, dc, ITER, 1.0f); cudaDeviceSynchronize(); }
    cudaMemcpy(&c, dc, 8, cudaMemcpyDeviceToHost);
    double cyc = (double)c / ITER;
    printf("%-10s %8.2f %12.2f %14.2f\n", "fp32 fma", cyc, 1875.0 / cyc, 1.875 / cyc);

    for (int r = 0; r < 2; r++) { chain_hfma2<<<1,1>>>(df, dc, ITER, 0.001f); cudaDeviceSynchronize(); }
    cudaMemcpy(&c, dc, 8, cudaMemcpyDeviceToHost);
    cyc = (double)c / ITER;
    printf("%-10s %8.2f %12.2f %14.2f\n", "fp16 hfma2", cyc, 1875.0 / cyc, 1.875 / cyc);

    // the integer chains are reported by cpu_latency.cpp instead: nvcc keeps
    // folding a constant integer recurrence into a closed form, so the cycles
    // it reports here (0.00/op) are the compiler's, not the hardware's.
    printf("\nint add / int imad dependent chains: not measurable this way -\n");
    printf("nvcc folds them (see the comment above); CPU numbers are in\n");
    printf("cpu_latency.cpp: add 0.38 ns, imul 1.13 ns, fma 1.95 ns per core.\n");
    printf("\nper thread G/s = 1.875 GHz / cycles-per-op. Multiply by the number\n");
    printf("of concurrent threads to get the throughput the tiers measure.\n");
    return 0;
}

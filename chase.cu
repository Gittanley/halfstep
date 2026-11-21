// chase.cu - pointer chasing: the archetypal "sequential, irregular" load.
// One thread, dependent loads, no arithmetic to speak of. On the CPU this is
// an out-of-order core with prefetchers; on the GPU it is one lane stalling
// on global memory with nothing else to run. 4096 hops, 64 MB table.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define HOPS 4096
#define N    (16u << 20)          // 16M x 4 B = 64 MB, far beyond L2

__global__ void chase(unsigned *tab, int hops, unsigned long long *cyc, unsigned *out)
{
    unsigned idx = 0;
    unsigned long long t0 = clock64();
    for (int i = 0; i < hops; i++) idx = tab[idx];
    unsigned long long t1 = clock64();
    cyc[0] = t1 - t0;
    out[0] = idx;
}

int main()
{
    // random cycle over the whole table
    unsigned *h = (unsigned *)malloc((size_t)N * 4);
    unsigned *perm = (unsigned *)malloc((size_t)N * 4);
    for (unsigned i = 0; i < N; i++) perm[i] = i;
    srand(12345);
    for (unsigned i = N - 1; i > 0; i--) {
        unsigned j = (unsigned)rand() % (i + 1);
        unsigned t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (unsigned i = 0; i < N; i++) h[perm[i]] = perm[(i + 1) % N];

    unsigned *d; unsigned long long *dc; unsigned *do_;
    cudaMalloc(&d, (size_t)N * 4);
    cudaMalloc(&dc, 8); cudaMalloc(&do_, 4);
    cudaMemcpy(d, h, (size_t)N * 4, cudaMemcpyHostToDevice);

    chase<<<1,1>>>(d, HOPS, dc, do_);
    cudaDeviceSynchronize();
    chase<<<1,1>>>(d, HOPS, dc, do_);
    cudaDeviceSynchronize();
    unsigned long long c = 0;
    cudaMemcpy(&c, dc, 8, cudaMemcpyDeviceToHost);

    double cyc_per_hop = (double)c / HOPS;
    printf("GPU, 1 thread, 64 MB random table:\n");
    printf("  %.1f cycles per dependent load = %.1f ns at 1875 MHz\n",
           cyc_per_hop, cyc_per_hop / 1.875);
    printf("  -> %.2f M hops/s per thread\n", 1875.0 / cyc_per_hop / 1000.0);
    printf("  (a CPU core does the same hop in ~80-100 ns; the GPU only wins\n");
    printf("   once you run thousands of these chains at once - here there is\n");
    printf("   one thread and its 64 MB table, so nothing hides the latency.)\n");
    return 0;
}

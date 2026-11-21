// cpu_chase.cpp - same experiment as chase.cu, same 64 MB random table.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
static const unsigned N = 16u << 20, HOPS = 4096;

int main()
{
    unsigned *h = (unsigned *)malloc((size_t)N * 4);
    unsigned *perm = (unsigned *)malloc((size_t)N * 4);
    for (unsigned i = 0; i < N; i++) perm[i] = i;
    srand(12345);
    for (unsigned i = N - 1; i > 0; i--) {
        unsigned j = (unsigned)rand() % (i + 1);
        unsigned t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (unsigned i = 0; i < N; i++) h[perm[i]] = perm[(i + 1) % N];

    uint32_t idx = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < HOPS; i++) idx = h[idx];
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double>(t1 - t0).count() * 1e9 / HOPS;

    printf("CPU, 1 thread, 64 MB random table:\n");
    printf("  %.1f ns per dependent load -> %.2f M hops/s\n", ns, 1000.0 / ns);
    printf("  (out-of-order core + prefetchers vs one GPU lane; the GPU needs\n");
    printf("   thousands of concurrent chains to make its 400-600 ns DRAM\n");
    printf("   latency irrelevant)\n");
    printf("(idx %u)\n", idx);
    return 0;
}

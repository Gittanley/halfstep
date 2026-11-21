// cpu_latency.cpp - dependent-chain latency, per core. This is the
// "sequential work" case the GPU cannot win: one chain, nothing to hide
// behind. Inline asm keeps the compiler from folding the chain.
#include <cstdio>
#include <cstdint>
#include <chrono>
typedef std::chrono::steady_clock clk;
static const long N = 200000000L;

double ns_per_call(uint32_t *du, float *df, long n, int which);

int main()
{
    uint32_t u = 1; float f = 1.0f; volatile uint32_t sink;

    auto t0 = clk::now();
    for (long i = 0; i < N; i++) asm volatile("add $1, %0" : "+r"(u));
    auto t1 = clk::now();
    double add_ns = std::chrono::duration<double>(t1 - t0).count() * 1e9 / N;
    sink = u;

    t0 = clk::now();
    for (long i = 0; i < N; i++) asm volatile("imul %1, %0" : "+r"(u) : "r"(1664525u));
    t1 = clk::now();
    double mul_ns = std::chrono::duration<double>(t1 - t0).count() * 1e9 / N;
    sink = u;

    t0 = clk::now();
    for (long i = 0; i < N; i++) asm volatile("vfmadd132ss %1, %2, %0" : "+x"(f) : "x"(1.0000001f), "x"(1.0f));
    t1 = clk::now();
    double fma_ns = std::chrono::duration<double>(t1 - t0).count() * 1e9 / N;
    sink = (uint32_t)f;

    printf("per core, dependent chain (1 thread):\n");
    printf("  int add  : %.2f ns/op = %.3f G/s\n", add_ns, 1.0 / add_ns);
    printf("  int imul : %.2f ns/op = %.3f G/s\n", mul_ns, 1.0 / mul_ns);
    printf("  fp32 fma : %.2f ns/op = %.3f G/s\n", fma_ns, 1.0 / fma_ns);
    printf("\n(sink %u)\n", sink);
    return 0;
}

// What does the per-row activation scale cost in the GEMM epilogue?
//
// The integer forward GEMM's epilogue is `out[idx] = (float)acc * s_x[m] * gamma[n]`. If the pipeline
// can live with ONE scale per tensor (static scales), that load becomes a register. This measures the
// three variants on the model's real output shapes so the decision rests on a number:
//   A per-row  s_x[m]        (what ships today)
//   B scalar   s (one value)  (static scale)
//   C scalar + fused absmax   (one scale AND the max for the next tensor, atomicMax per block)
//
// Build: nvcc -O3 -std=c++17 -arch=native -o bench/ep_scale.exe bench/ep_scale.cu
#include <cstdio>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

// 16x16 threads, each owns 4 rows x 8 cols, same tile as the real kernel.
template <int MODE>
__global__ void ep_kernel(const int *__restrict__ acc, const float *__restrict__ s_x,
                          const float *__restrict__ gamma, float *__restrict__ out,
                          float *__restrict__ smax, int M, int N, float s_static)
{
    const int BM = 64, BN = 128;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float lmax[256];
    float local = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int m = m0 + ty + i * 16;
        if (m >= M) continue;
        float sx = (MODE == 0) ? s_x[m] : s_static;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int n = n0 + tx + j * 16;
            if (n >= N) continue;
            long idx = (long)m * N + n;
            float v = (float)acc[idx] * sx * gamma[n];
            out[idx] = v;
            if (MODE == 2) local = fmaxf(local, fabsf(v));
        }
    }
    if (MODE == 2) {
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 16));
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 8));
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 4));
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 2));
        local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 1));
        int tid = ty * 16 + tx;
        if ((tid & 31) == 0) lmax[tid >> 5] = local;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            for (int w = 0; w < 8; w++) m = fmaxf(m, lmax[w]);
            atomicMax(reinterpret_cast<int *>(smax), __float_as_int(m));
        }
    }
}

static float bench(int mode, const int *d_acc, const float *d_sx, const float *d_g,
                   float *d_out, float *d_smax, int M, int N, float s)
{
    dim3 block(16, 16), grid((N + 127) / 128, (M + 63) / 64);
    float best = 1e9f;
    for (int r = 0; r < 6; r++) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        if (mode == 0) ep_kernel<0><<<grid, block>>>(d_acc, d_sx, d_g, d_out, d_smax, M, N, s);
        else if (mode == 1) ep_kernel<1><<<grid, block>>>(d_acc, d_sx, d_g, d_out, d_smax, M, N, s);
        else ep_kernel<2><<<grid, block>>>(d_acc, d_sx, d_g, d_out, d_smax, M, N, s);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    return best;
}

int main()
{
    struct Shape { int M, N; const char *name; };
    Shape shapes[] = {{16384, 2048, "w1/w2 out 16384x2048"}, {16384, 1536, "qkv out 16384x1536"},
                      {16384, 512, "proj out 16384x512"}};
    for (int si = 0; si < 3; si++) {
        int M = shapes[si].M, N = shapes[si].N;
        size_t n = (size_t)M * N;
        std::vector<int> h_acc(n, 7);
        std::vector<float> h_sx(M, 0.01f), h_g(N, 0.02f);
        int *d_acc; float *d_sx, *d_g, *d_out, *d_smax;
        CHECK(cudaMalloc(&d_acc, n * sizeof(int)));
        CHECK(cudaMalloc(&d_sx, M * sizeof(float)));
        CHECK(cudaMalloc(&d_g, N * sizeof(float)));
        CHECK(cudaMalloc(&d_out, n * sizeof(float)));
        CHECK(cudaMalloc(&d_smax, sizeof(float)));
        CHECK(cudaMemcpy(d_acc, h_acc.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_sx, h_sx.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_g, h_g.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        float a = bench(0, d_acc, d_sx, d_g, d_out, d_smax, M, N, 0.01f);
        float b = bench(1, d_acc, d_sx, d_g, d_out, d_smax, M, N, 0.01f);
        float c = bench(2, d_acc, d_sx, d_g, d_out, d_smax, M, N, 0.01f);
        double bytes = n * (sizeof(int) + sizeof(float));
        printf("%-24s per-row %7.3f ms (%5.0f GB/s) | scalar %7.3f (%5.0f) | scalar+absmax %7.3f (%5.0f)\n",
               shapes[si].name, a, bytes / a / 1e6, b, bytes / b / 1e6, c, bytes / c / 1e6);
    }
    return 0;
}

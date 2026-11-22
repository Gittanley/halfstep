// bench/qvec.cu -- the activation quantiser, scalar (current) against vectorised.
//
// The current kernel in trainer/csrc/intgemm.cu reads and writes one float / one signed char per
// instruction and walks the row twice. In the step profile the three quantiser kernels together cost
// 129 ms of 991 ms, which is far above what the bytes involved can explain, so the question here is
// how much of that is unvectorised access.
//
// Build: nvcc -O3 -std=c++17 -arch=native -o bench/qvec.exe bench/qvec.cu
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// ---- current implementation, copied from trainer/csrc/intgemm.cu -------------------------------
__global__ void qacts_rows_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                                  signed char * __restrict__ q, float * __restrict__ s,
                                  float * __restrict__ s_max, int M, int N)
{
    __shared__ float warp_max[32];
    const int row = blockIdx.x;
    const float *xr = x + (size_t)row * N;
    float mx = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        mx = fmaxf(mx, fabsf(xr[i] * (gamma ? gamma[i] : 1.f)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        const float scale = m > 0.f ? m / 127.f : 1.f;
        s[row] = scale;
        if (s_max) atomicMax((int *)s_max, __float_as_int(scale));
        warp_max[0] = scale > 0.f ? 1.f / scale : 0.f;
    }
    __syncthreads();
    const float inv = warp_max[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = xr[i] * (gamma ? gamma[i] : 1.f) * inv;
        int iv = __float2int_rn(v);
        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        q[(size_t)row * N + i] = (signed char)iv;
    }
}

// ---- vectorised: float4 loads, one int word (4 codes) per store, values kept in registers -------
__global__ void qacts_rows4_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                                   signed char * __restrict__ q, float * __restrict__ s,
                                   float * __restrict__ s_max, int M, int N)
{
    __shared__ float warp_max[32];
    const int row = blockIdx.x;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    const float4 *gr = reinterpret_cast<const float4 *>(gamma);
    const int per = (n4 + blockDim.x - 1) / blockDim.x;   // float4s per thread, N % (4*blockDim) may be nonzero
    float4 v[8];
    float mx = 0.f;
    for (int j = 0; j < per && j < 8; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < n4) {
            v[j] = xr[i];
            if (gr) {
                const float4 g = gr[i];
                v[j].x *= g.x; v[j].y *= g.y; v[j].z *= g.z; v[j].w *= g.w;
            }
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)),
                                 fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        const float scale = m > 0.f ? m / 127.f : 1.f;
        s[row] = scale;
        if (s_max) atomicMax((int *)s_max, __float_as_int(scale));
        warp_max[0] = scale > 0.f ? 1.f / scale : 0.f;
    }
    __syncthreads();
    const float inv = warp_max[0];
    int *qw = reinterpret_cast<int *>(q + (size_t)row * N);
    for (int j = 0; j < per && j < 8; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < n4) {
            int c0 = __float2int_rn(v[j].x * inv), c1 = __float2int_rn(v[j].y * inv);
            int c2 = __float2int_rn(v[j].z * inv), c3 = __float2int_rn(v[j].w * inv);
            c0 = max(-127, min(127, c0)); c1 = max(-127, min(127, c1));
            c2 = max(-127, min(127, c2)); c3 = max(-127, min(127, c3));
            qw[i] = (c0 & 0xff) | ((c1 & 0xff) << 8) | ((c2 & 0xff) << 16) | ((c3 & 0xff) << 24);
        }
    }
}

struct Shape { int M, N; };

int main(void)
{
    Shape shapes[] = {{16384, 2048}, {16384, 512}, {4096, 8192}};
    for (int si = 0; si < 3; si++) {
        const int M = shapes[si].M, N = shapes[si].N;
        float *hx = (float *)malloc((size_t)M * N * 4), *hg = (float *)malloc((size_t)N * 4);
        signed char *hq1 = (signed char *)malloc((size_t)M * N), *hq2 = (signed char *)malloc((size_t)M * N);
        float *hs1 = (float *)malloc((size_t)M * 4), *hs2 = (float *)malloc((size_t)M * 4);
        srand(7);
        for (size_t i = 0; i < (size_t)M * N; i++) hx[i] = 0.01f * (float)((rand() % 2000) - 1000) / 1000.f;
        for (int i = 0; i < N; i++) hg[i] = 0.5f + (float)(rand() % 100) / 100.f;
        float *dx, *dg, *ds1, *ds2, *dsmax;
        signed char *dq1, *dq2;
        CK(cudaMalloc(&dx, (size_t)M * N * 4)); CK(cudaMalloc(&dg, (size_t)N * 4));
        CK(cudaMalloc(&dq1, (size_t)M * N));    CK(cudaMalloc(&dq2, (size_t)M * N));
        CK(cudaMalloc(&ds1, (size_t)M * 4));    CK(cudaMalloc(&ds2, (size_t)M * 4));
        CK(cudaMalloc(&dsmax, 4));
        CK(cudaMemcpy(dx, hx, (size_t)M * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dg, hg, (size_t)N * 4, cudaMemcpyHostToDevice));

        // bit-exactness: same inputs, same scales, identical codes
        CK(cudaMemset(dsmax, 0, 4));
        qacts_rows_kernel<<<M, 256>>>(dx, dg, dq1, ds1, dsmax, M, N);
        float smax1; CK(cudaMemcpy(&smax1, dsmax, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(dsmax, 0, 4));
        qacts_rows4_kernel<<<M, 256>>>(dx, dg, dq2, ds2, dsmax, M, N);
        float smax2; CK(cudaMemcpy(&smax2, dsmax, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hq1, dq1, (size_t)M * N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hq2, dq2, (size_t)M * N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs1, ds1, (size_t)M * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs2, ds2, (size_t)M * 4, cudaMemcpyDeviceToHost));
        long bad = 0;
        for (size_t i = 0; i < (size_t)M * N; i++) bad += (hq1[i] != hq2[i]);
        long bads = 0;
        for (int i = 0; i < M; i++) bads += (hs1[i] != hs2[i]);
        const int bytes = M * N;
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 12; rep++) {
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            for (int which = 0; which < 2; which++) {
                CK(cudaEventRecord(a));
                if (which == 0) qacts_rows_kernel<<<M, 256>>>(dx, dg, dq1, ds1, dsmax, M, N);
                else            qacts_rows4_kernel<<<M, 256>>>(dx, dg, dq2, ds2, dsmax, M, N);
                CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
                float ms; CK(cudaEventElapsedTime(&ms, a, b));
                if (rep >= 2 && ms < best[which]) best[which] = ms;
            }
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        }
        printf("M=%d N=%d  codes bad=%ld  scales bad=%ld  smax %.6f/%.6f  read+write %.1f MB\n",
               M, N, bad, bads, smax1, smax2, 2.0 * bytes * 4 / 1e6);
        printf("  scalar      %.3f ms  %.0f GB/s\n", best[0], (2.0 * bytes * 4) / best[0] / 1e6);
        printf("  float4      %.3f ms  %.0f GB/s   %.2fx\n", best[1],
               (2.0 * bytes * 4) / best[1] / 1e6, best[0] / best[1]);
        cudaFree(dx); cudaFree(dg); cudaFree(dq1); cudaFree(dq2); cudaFree(ds1); cudaFree(ds2); cudaFree(dsmax);
        free(hx); free(hg); free(hq1); free(hq2); free(hs1); free(hs2);
    }
    return 0;
}

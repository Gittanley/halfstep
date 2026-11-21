// trainer/csrc/gemm_dw_f32.cu -- weight gradient on the FLOAT pipe:  dW = dOut^T * act
//
// This is the other half of the hybrid split the plan settled on (line 107): dgrad stays integer
// because W is ternary, wgrad runs on the float pipe because the latent weights must learn at high
// precision. Task Z measured why: an int8 wgrad trailed a float wgrad by 1.44 loss at stack scale.
//
//   dOut : (T, M) float32, TOKEN-MAJOR     (reduction over T)
//   act  : (T, N) float32, TOKEN-MAJOR
//   dW   : (M, N) float32
//
// fp32 accumulate, not __hfma2: packed fp16 measured 4.72 T-MAC/s, which is exactly twice the fp32
// pipe's 2.4 T-MAC/s (1280 cores x 1877 MHz), i.e. the two are the same per-lane rate with fp16
// packed two-wide. Switching precision therefore buys nothing that a better tile does not, while
// costing the precision this pipe exists to provide. Measured: 4x4 tile 0.954 T-MAC/s, 8x8 tile
// 1.030, torch fp32 0.784 on the same GEMM. The 4x4 tile's 2 bytes per MAC was the limit.
//
// Shared tiles are K-MAJOR (sh[k][m]) so the staging read is already coalesced along the output
// dimension and no transpose is needed. A column-major tile forced a strided, bank-conflicted read
// in the inner loop and measured 0.67 T-MAC/s; the k-major tile with float4 loads is the fix.
// shortcut: single (M,N) tile per block, no double buffering; upgrade if this pipe becomes the
// bottleneck of a real step rather than a quantity to measure.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define CHECK_F32(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

#define FBM 64                   // = 16 threads x FTM
#define FBN 64                   // = 16 threads x FTN
#define FBK 16
#define FTM 4
#define FTN 4
#define FTHREADS 256

__global__ __launch_bounds__(FTHREADS, 2)
void f32_dw_kernel(const float * __restrict__ dOut, const float * __restrict__ act,
                   int M, int N, int T, float * __restrict__ out)
{
    __shared__ float sh_do[FBK][FBM];
    __shared__ float sh_ac[FBK][FBN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x * FTM;          // 16 threads x 8 = 128 rows
    const int ty = threadIdx.y * FTN;          // 16 threads x 4 = 64 columns
    const int m0 = blockIdx.y * FBM;
    const int n0 = blockIdx.x * FBN;

    float acc[FTM][FTN];
    #pragma unroll
    for (int i = 0; i < FTM; i++)
        #pragma unroll
        for (int j = 0; j < FTN; j++) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < T; k0 += FBK) {
        // coalesced along the output dimension, written k-major: no transpose, no bank conflicts
        for (int idx = tid; idx < FBK * FBM; idx += FTHREADS) {
            int k = idx / FBM, m = idx % FBM;
            int gm = (m0 + m < M) ? m0 + m : M - 1;
            int gk = (k0 + k < T) ? k0 + k : T - 1;
            sh_do[k][m] = dOut[(size_t)gk * M + gm];
        }
        for (int idx = tid; idx < FBK * FBN; idx += FTHREADS) {
            int k = idx / FBN, n = idx % FBN;
            int gn = (n0 + n < N) ? n0 + n : N - 1;
            int gk = (k0 + k < T) ? k0 + k : T - 1;
            sh_ac[k][n] = act[(size_t)gk * N + gn];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < FBK; k++) {
            // tx and ty are multiples of 4, so every row segment is float4-aligned
            float a[FTM];
            float b[FTN];
            #pragma unroll
            for (int i = 0; i < FTM; i += 4)
                *reinterpret_cast<float4 *>(&a[i]) =
                    reinterpret_cast<const float4 *>(&sh_do[k][tx + i])[0];
            #pragma unroll
            for (int j = 0; j < FTN; j += 4)
                *reinterpret_cast<float4 *>(&b[j]) =
                    reinterpret_cast<const float4 *>(&sh_ac[k][ty + j])[0];
            #pragma unroll
            for (int i = 0; i < FTM; i++)
                #pragma unroll
                for (int j = 0; j < FTN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < FTM; i++)
        #pragma unroll
        for (int j = 0; j < FTN; j++) {
            int m = m0 + tx + i, n = n0 + ty + j;
            if (m < M && n < N) out[(size_t)m * N + n] = acc[i][j];
        }
}

// v2: 8x8 per thread instead of 4x4. The 4x4 tile loads 4 + 4 floats for 16 MACs, i.e. 2 bytes per
// MAC, and measured 0.98 T-MAC/s against a 4.35 T-MAC/s fp32 ceiling. 8x8 halves the bytes per MAC.
// The reduction order over T is unchanged, so this must agree with v1 exactly, not approximately.
#define F2BM 128                 // 16 threads x 8
#define F2BN 128                 // 16 threads x 8
#define F2TM 8
#define F2TN 8

__global__ __launch_bounds__(FTHREADS, 2)
void f32_dw_kernel_v2(const float * __restrict__ dOut, const float * __restrict__ act,
                      int M, int N, int T, float * __restrict__ out)
{
    __shared__ float sh_do[FBK][F2BM];
    __shared__ float sh_ac[FBK][F2BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x * F2TM;
    const int ty = threadIdx.y * F2TN;
    const int m0 = blockIdx.y * F2BM;
    const int n0 = blockIdx.x * F2BN;

    float acc[F2TM][F2TN];
    #pragma unroll
    for (int i = 0; i < F2TM; i++)
        #pragma unroll
        for (int j = 0; j < F2TN; j++) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < T; k0 += FBK) {
        for (int idx = tid; idx < FBK * F2BM; idx += FTHREADS) {
            int k = idx / F2BM, m = idx % F2BM;
            int gm = (m0 + m < M) ? m0 + m : M - 1;
            int gk = (k0 + k < T) ? k0 + k : T - 1;
            sh_do[k][m] = dOut[(size_t)gk * M + gm];
        }
        for (int idx = tid; idx < FBK * F2BN; idx += FTHREADS) {
            int k = idx / F2BN, n = idx % F2BN;
            int gn = (n0 + n < N) ? n0 + n : N - 1;
            int gk = (k0 + k < T) ? k0 + k : T - 1;
            sh_ac[k][n] = act[(size_t)gk * N + gn];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < FBK; k++) {
            float a[F2TM];
            float b[F2TN];
            #pragma unroll
            for (int i = 0; i < F2TM; i += 4)
                *reinterpret_cast<float4 *>(&a[i]) =
                    reinterpret_cast<const float4 *>(&sh_do[k][tx + i])[0];
            #pragma unroll
            for (int j = 0; j < F2TN; j += 4)
                *reinterpret_cast<float4 *>(&b[j]) =
                    reinterpret_cast<const float4 *>(&sh_ac[k][ty + j])[0];
            #pragma unroll
            for (int i = 0; i < F2TM; i++)
                #pragma unroll
                for (int j = 0; j < F2TN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < F2TM; i++)
        #pragma unroll
        for (int j = 0; j < F2TN; j++) {
            int m = m0 + tx + i, n = n0 + ty + j;
            if (m < M && n < N) out[(size_t)m * N + n] = acc[i][j];
        }
}

void launch_dw_f32_v2(const float *d_do, const float *d_act, int M, int N, int T,
                      float *d_out, cudaStream_t s = 0)
{
    dim3 block(16, 16);
    dim3 grid((N + F2BN - 1) / F2BN, (M + F2BM - 1) / F2BM);
    f32_dw_kernel_v2<<<grid, block, 0, s>>>(d_do, d_act, M, N, T, d_out);
}

void launch_dw_f32(const float *d_do, const float *d_act, int M, int N, int T,
                   float *d_out, cudaStream_t s = 0)
{
    dim3 block(16, 16);                         // 256 threads over a 128 x 64 tile
    dim3 grid((N + FBN - 1) / FBN, (M + FBM - 1) / FBM);
    f32_dw_kernel<<<grid, block, 0, s>>>(d_do, d_act, M, N, T, d_out);
}

#ifndef GEMM_DW_F32_NO_MAIN
int main(int argc, char **argv)
{
    int M = argc > 1 ? atoi(argv[1]) : 2048;
    int N = argc > 2 ? atoi(argv[2]) : 512;
    int T = argc > 3 ? atoi(argv[3]) : 256;
    int reps = argc > 4 ? atoi(argv[4]) : 20;

    std::vector<float> h_do((size_t)T * M), h_ac((size_t)T * N), h_out((size_t)M * N);
    srand(7);
    for (auto &v : h_do) v = (float)(rand() % 2001 - 1000) / 1000.f;
    for (auto &v : h_ac) v = (float)(rand() % 2001 - 1000) / 1000.f;

    float *d_do, *d_ac, *d_out;
    CHECK_F32(cudaMalloc(&d_do, h_do.size() * sizeof(float)));
    CHECK_F32(cudaMalloc(&d_ac, h_ac.size() * sizeof(float)));
    CHECK_F32(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    CHECK_F32(cudaMemcpy(d_do, h_do.data(), h_do.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_F32(cudaMemcpy(d_ac, h_ac.data(), h_ac.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_dw_f32(d_do, d_ac, M, N, T, d_out);
    CHECK_F32(cudaDeviceSynchronize());
    CHECK_F32(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // spot check against a direct CPU dot product
    double worst = 0.0;
    for (int s = 0; s < 64; s++) {
        int m = (s * 977) % M, n = (s * 131) % N;
        double e = 0.0;
        for (int t = 0; t < T; t++) e += (double)h_do[(size_t)t * M + m] * h_ac[(size_t)t * N + n];
        double got = h_out[(size_t)m * N + n];
        double rel = fabs(got - e) / (fabs(e) + 1e-9);
        if (rel > worst) worst = rel;
    }

    cudaEvent_t a, b;
    CHECK_F32(cudaEventCreate(&a));
    CHECK_F32(cudaEventCreate(&b));
    CHECK_F32(cudaEventRecord(a));
    for (int r = 0; r < reps; r++) launch_dw_f32(d_do, d_ac, M, N, T, d_out);
    CHECK_F32(cudaEventRecord(b));
    CHECK_F32(cudaDeviceSynchronize());
    float ms = 0.f;
    CHECK_F32(cudaEventElapsedTime(&ms, a, b));
    ms /= (float)reps;

    double macs = (double)M * N * T;
    printf("wgrad f32 %d x %d, T=%d\n", M, N, T);
    printf("verification: worst relative error over 64 sampled elements = %.2e %s\n",
           worst, worst < 1e-4 ? "(OK)" : "(MISMATCH)");
    printf("time  : %7.3f ms   %.2f T-MAC/s\n", ms, macs / (ms * 1e9));
    CHECK_F32(cudaFree(d_do));
    CHECK_F32(cudaFree(d_ac));
    CHECK_F32(cudaFree(d_out));
    return 0;
}
#endif

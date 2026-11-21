// trainer/csrc/gemm_dx.cu -- integer activation gradient:  dX = dOut * W
//
//   dOut   : (T, K) int8, per-TOKEN scale s_o         (K = this layer's output width)
//   codes_T: (N, K/4) uint8, ternary codes of W TRANSPOSED, i.e. row n holds
//            the K ternary weights that feed output channel n
//   dX     : (T, N) float32 = acc_int32 * s_o[t]
//
// Two things differ from the forward kernel, and both matter:
//
// 1. No gamma in the epilogue. The forward applies the per-output-channel scale
//    there because it varies along the OUTPUT axis. Here the output axis is the
//    INPUT width, and W's per-row scale varies along the REDUCTION axis, so it
//    cannot be factored out of the integer sum. The caller folds gamma into the
//    floating-point dOut before quantising, which is why the driver measures how
//    much that costs.
//
// 2. The codes are the transpose of the forward codes built by the SAME
//    quantisation (trainer/q158.py:pack_ternary_dx), so the signs the backward
//    sees are exactly the signs the forward used.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "q1_58.cuh"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

#define BM 64
#define BN 128
#define BK 128
#define KW (BK / 4)
#define TM 4
#define TN 8
#define THREADS 256

static inline int decode_code_dx(int c) { return c == 0 ? -1 : (c == 2 ? 1 : 0); }

__global__ __launch_bounds__(THREADS, 2)
void dp4a_dx_kernel(const signed char * __restrict__ dOut,
                    const unsigned char * __restrict__ codes_T,
                    const float * __restrict__ s_o,
                    int M, int N, int K,
                    int * __restrict__ acc_out,
                    float * __restrict__ out)
{
    __shared__ unsigned lut[256];
    __shared__ unsigned sh_x[BM][KW + 4];
    __shared__ unsigned sh_w[BN][KW + 4];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 256) lut[tid] = Q158_LUT[tid];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int KW_total = K / 4;

    int acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;
    __syncthreads();

    for (int kk0 = 0; kk0 < KW_total; kk0 += KW) {
        #pragma unroll
        for (int it = 0; it < (BM * KW) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int r = idx / KW, c = idx - r * KW;
            int m = m0 + r;
            sh_x[r][c] = (m < M && kk0 + c < KW_total)
                ? reinterpret_cast<const unsigned *>(dOut)[(long)m * KW_total + kk0 + c] : 0u;
        }
        #pragma unroll
        for (int it = 0; it < (BN * KW) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int r = idx / KW, c = idx - r * KW;
            int n = n0 + r;
            unsigned char b = (n < N && kk0 + c < KW_total) ? codes_T[(long)n * KW_total + kk0 + c] : (unsigned char)1;
            sh_w[r][c] = lut[b];
        }
        __syncthreads();

        #pragma unroll
        for (int kq = 0; kq < KW / 4; kq++) {
            unsigned ax[TM][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_x[ty + i * 16][kq * 4]);
                ax[i][0] = v.x; ax[i][1] = v.y; ax[i][2] = v.z; ax[i][3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_w[tx + j * 16][kq * 4]);
                unsigned bw[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int i = 0; i < TM; i++)
                    #pragma unroll
                    for (int q = 0; q < 4; q++)
                        acc[i][j] = __dp4a((int)ax[i][q], (int)bw[q], acc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int m = m0 + ty + i * 16;
        if (m >= M) continue;
        float sx = s_o[m];
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int n = n0 + tx + j * 16;
            if (n >= N) continue;
            long idx = (long)m * N + n;
            if (acc_out) acc_out[idx] = acc[i][j];
            out[idx] = (float)acc[i][j] * sx;
        }
    }
}

void launch_dx(const signed char *dO, const unsigned char *dC, const float *dS,
                   int M, int N, int K, int *d_acc, float *d_out)
{
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_dx_kernel<<<grid, block>>>(dO, dC, dS, M, N, K, d_acc, d_out);
}

__global__ __launch_bounds__(THREADS, 2)
void dp4a_dx8_kernel(const signed char * __restrict__ dOut,
                     const signed char * __restrict__ w8,
                    const float * __restrict__ s_o,
                    int M, int N, int K,
                    int * __restrict__ acc_out,
                    float * __restrict__ out)
{
    __shared__ unsigned sh_x[BM][KW + 4];
    __shared__ unsigned sh_w[BN][KW + 4];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int KW_total = K / 4;

    int acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;
    __syncthreads();

    for (int kk0 = 0; kk0 < KW_total; kk0 += KW) {
        #pragma unroll
        for (int it = 0; it < (BM * KW) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int r = idx / KW, c = idx - r * KW;
            int m = m0 + r;
            sh_x[r][c] = (m < M && kk0 + c < KW_total)
                ? reinterpret_cast<const unsigned *>(dOut)[(long)m * KW_total + kk0 + c] : 0u;
        }
        #pragma unroll
        for (int it = 0; it < (BN * KW) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int r = idx / KW, c = idx - r * KW;
            int n = n0 + r;
            sh_w[r][c] = (n < N && kk0 + c < KW_total)
                ? reinterpret_cast<const unsigned *>(w8)[(long)n * KW_total + kk0 + c] : 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int kq = 0; kq < KW / 4; kq++) {
            unsigned ax[TM][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_x[ty + i * 16][kq * 4]);
                ax[i][0] = v.x; ax[i][1] = v.y; ax[i][2] = v.z; ax[i][3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_w[tx + j * 16][kq * 4]);
                unsigned bw[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int i = 0; i < TM; i++)
                    #pragma unroll
                    for (int q = 0; q < 4; q++)
                        acc[i][j] = __dp4a((int)ax[i][q], (int)bw[q], acc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int m = m0 + ty + i * 16;
        if (m >= M) continue;
        float sx = s_o[m];
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int n = n0 + tx + j * 16;
            if (n >= N) continue;
            long idx = (long)m * N + n;
            if (acc_out) acc_out[idx] = acc[i][j];
            out[idx] = (float)acc[i][j] * sx;
        }
    }
}

void launch_dx8(const signed char *dO, const signed char *dC, const float *dS,
                   int M, int N, int K, int *d_acc, float *d_out)
{
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_dx8_kernel<<<grid, block>>>(dO, dC, dS, M, N, K, d_acc, d_out);
}

#ifndef INTGEMM_NO_MAIN
int main(int argc, char **argv)
{
    struct Shape { int T, N, K; const char *name; };
    Shape shapes[] = {
        {4096, 2048,  512, "ffn_down dX (4096x2048, K=512)"},
        {4096,  512, 1536, "qkv      dX (4096x512,  K=1536)"},
        { 517,  515,  388, "tail     dX (517x515,   K=388)"},
    };
    const bool verify_only = (argc > 1 && strcmp(argv[1], "--verify-only") == 0);
    int rc = 0;

    for (int si = 0; si < 3; si++) {
        int M = shapes[si].T, N = shapes[si].N, K = shapes[si].K;
        if (K % 4) { printf("K must be a multiple of 4\n"); return 1; }
        size_t no = (size_t)M * N;
        int Mv = (si == 2) ? M : 1024;
        std::vector<signed char> ho((size_t)Mv * K);
        std::vector<unsigned char> hc((size_t)N * (K / 4));
        std::vector<float> hs(Mv);
        srand(9001 + si);
        for (size_t q = 0; q < ho.size(); q++) ho[q] = (signed char)((rand() % 255) - 127);
        for (size_t q = 0; q < hc.size(); q++) hc[q] = (unsigned char)(rand() % 256);
        for (int m = 0; m < Mv; m++) hs[m] = 0.001f + 0.002f * (rand() % 100) / 100.0f;

        signed char *dO; unsigned char *dC; float *dS; int *d_acc; float *d_out;
        CHECK(cudaMalloc(&dO, (size_t)M * K)); CHECK(cudaMalloc(&dC, (size_t)N * (K / 4)));
        CHECK(cudaMalloc(&dS, M * sizeof(float)));
        CHECK(cudaMalloc(&d_acc, no * sizeof(int))); CHECK(cudaMalloc(&d_out, no * sizeof(float)));
        CHECK(cudaMemcpy(dO, ho.data(), (size_t)Mv * K, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dC, hc.data(), (size_t)N * (K / 4), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(dS, hs.data(), Mv * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_acc, 0, no * sizeof(int)));

        launch_dx(dO, dC, dS, Mv, N, K, d_acc, d_out);
        CHECK(cudaDeviceSynchronize());

        std::vector<int> hacc(no); std::vector<float> hout(no);
        CHECK(cudaMemcpy(hacc.data(), d_acc, no * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hout.data(), d_out, no * sizeof(float), cudaMemcpyDeviceToHost));

        long bad_int = 0, bad_fp = 0;
        double max_rel = 0.0;
        for (int n = 0; n < N; n++)
            for (int m = 0; m < Mv; m++) {
                int ref = 0;
                for (int k = 0; k < K; k++) {
                    unsigned char b = hc[(size_t)n * (K / 4) + k / 4];
                    ref += (int)ho[(size_t)m * K + k] * decode_code_dx((b >> (2 * (k % 4))) & 3);
                }
                long idx = (long)m * N + n;
                if (hacc[idx] != ref) bad_int++;
                double want = (double)ref * hs[m];
                double rel = fabs(want - hout[idx]) / std::max(1e-30, fabs(want));
                if (!(rel <= 1e-6)) { bad_fp++; max_rel = std::max(max_rel, rel); }
            }
        printf("%-38s int32 exact: %s (%ld/%zu) | scaled: %s (max rel %.2e)\n",
               shapes[si].name, bad_int ? "FAIL" : "OK", bad_int, no,
               bad_fp ? "FAIL" : "OK", max_rel);
        if (bad_int || bad_fp) rc = 1;

        if (si == 0 && !verify_only) {
            double macs = (double)M * N * K;
            int reps = (int)std::max(8.0, ceil(8e-3 * 4.13e12 / macs));
            std::vector<float> samples;
            for (int run = 0; run < 5; run++) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0);
                for (int r = 0; r < reps; r++) launch_dx(dO, dC, dS, M, N, K, nullptr, d_out);
                cudaEventRecord(e1); CHECK(cudaEventSynchronize(e1));
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                samples.push_back(ms);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            std::sort(samples.begin(), samples.end());
            double tmac = macs * reps / (samples[2] * 1e-3) / 1e12;
            printf("throughput (median of 5): %.2f T-MAC/s (forward 4.13, dW 3.42) "
                   "[min %.2f max %.2f ms, %d reps]\n", tmac, samples[0], samples[4], reps);

            // --- what does folding gamma into dOut cost? (deterministic) ---
            std::vector<double> dfp((size_t)Mv * K);
            std::vector<double> gk(K);
            for (int k = 0; k < K; k++) gk[k] = 0.004 + 0.002 * (rand() % 100) / 100.0;
            for (int m = 0; m < Mv; m++)
                for (int k = 0; k < K; k++)
                    dfp[(size_t)m * K + k] = ((rand() % 2000) - 1000) / 500.0;
            double absmax = 0.0;
            for (int m = 0; m < Mv; m++)
                for (int k = 0; k < K; k++)
                    absmax = std::max(absmax, fabs(dfp[(size_t)m * K + k] * gk[k]));
            double sfold = absmax / 127.0;
            std::vector<signed char> qfold((size_t)Mv * K);
            for (int m = 0; m < Mv; m++)
                for (int k = 0; k < K; k++) {
                    double v = dfp[(size_t)m * K + k] * gk[k] / sfold;
                    v = std::max(-127.0, std::min(127.0, round(v)));
                    qfold[(size_t)m * K + k] = (signed char)v;
                }
            std::vector<float> sfold_h(Mv, (float)sfold);
            CHECK(cudaMemcpy(dO, qfold.data(), (size_t)Mv * K, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(dS, sfold_h.data(), Mv * sizeof(float), cudaMemcpyHostToDevice));
            launch_dx(dO, dC, dS, Mv, N, K, nullptr, d_out);
            CHECK(cudaMemcpy(hout.data(), d_out, no * sizeof(float), cudaMemcpyDeviceToHost));
            double l2_exact = 0.0, l2_err = 0.0, worst = 0.0;
            for (int m = 0; m < Mv; m++)
                for (int n = 0; n < N; n++) {
                    double exact = 0.0;
                    for (int k = 0; k < K; k++) {
                        unsigned char b = hc[(size_t)n * (K / 4) + k / 4];
                        exact += dfp[(size_t)m * K + k] * gk[k] * decode_code_dx((b >> (2 * (k % 4))) & 3);
                    }
                    double e = hout[(long)m * N + n] - exact;
                    l2_exact += exact * exact; l2_err += e * e;
                    if (fabs(exact) > 1e-3) worst = std::max(worst, fabs(e / exact));
                }
            printf("gamma folded into dOut then int8: relative L2 error %.2f%%, worst element %.2f%%\n",
                   100.0 * sqrt(l2_err / l2_exact), 100.0 * worst);
        }
        cudaFree(dO); cudaFree(dC); cudaFree(dS); cudaFree(d_acc); cudaFree(d_out);
    }
    printf("%s\n", rc ? "RESULT: FAIL" : "VERIFY OK");
    return rc;
}
#endif  // INTGEMM_NO_MAIN

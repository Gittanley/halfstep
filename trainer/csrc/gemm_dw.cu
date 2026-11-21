// trainer/csrc/gemm_dw.cu -- integer weight gradient:  dW = dOut^T * activations
//
//   dOut : (T, M) int8, per-tensor scale s_o   (T = token block, the reduction axis)
//   act  : (T, N) int8, per-tensor scale s_a
//   dW   : (M, N) float32 = acc_int32 * s_o * s_a
//
// The reduction runs over tokens, so a per-token scale cannot be applied after integer
// accumulation (each term would need its own scale). Per-tensor, or per token-block,
// scales only. Each term is bounded by 127*127, so int32 is safe up to 133,144 tokens.
//
// Both operands are token-major, so staging reads coalesced along the output dimension
// and writes transposed into shared. After that the inner loop is identical to the
// forward ternary GEMM.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

#define BM 64
#define BN 128
#define BK 128            // tokens per reduction block
#define KW (BK / 4)
#define TM 4
#define TN 8
#define THREADS 256

__global__ __launch_bounds__(THREADS, 2)
void dp4a_dw_kernel(const signed char * __restrict__ dOut,
                    const signed char * __restrict__ act,
                    float s_o, float s_a,
                    int M, int N, int T,
                    int * __restrict__ acc_out,
                    float * __restrict__ out)
{
    __shared__ unsigned sh_do[BM][KW + 4];
    __shared__ unsigned sh_ac[BN][KW + 4];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    int acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;

    for (int k0 = 0; k0 < T; k0 += BK) {
        // dOut tile: four consecutive TOKENS are packed into one word (dp4a lanes are
        // the reduction axis here), read coalesced along the output dim, written transposed
        const int GP = BK / 4;
        #pragma unroll
        for (int it = 0; it < (BM * GP) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int c4 = idx / BM;             // token group of four
            int r = idx - c4 * BM;         // output-dim offset
            int i = m0 + r, t0 = k0 + c4 * 4;
            unsigned w = 0;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int tk = t0 + q;
                unsigned char b = (i < M && tk < T) ? (unsigned char)dOut[(long)tk * M + i] : 0u;
                w |= (unsigned)b << (8 * q);
            }
            sh_do[r][c4] = w;
        }
        #pragma unroll
        for (int it = 0; it < (BN * GP) / THREADS; it++) {
            int idx = tid + it * THREADS;
            int c4 = idx / BN;
            int r = idx - c4 * BN;
            int j = n0 + r, t0 = k0 + c4 * 4;
            unsigned w = 0;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int tk = t0 + q;
                unsigned char b = (j < N && tk < T) ? (unsigned char)act[(long)tk * N + j] : 0u;
                w |= (unsigned)b << (8 * q);
            }
            sh_ac[r][c4] = w;
        }
        __syncthreads();

        #pragma unroll
        // each kq consumes 4 words == 16 tokens
        for (int kq = 0; kq < KW / 4; kq++) {
            unsigned ax[TM][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_do[ty + i * 16][kq * 4]);
                ax[i][0] = v.x; ax[i][1] = v.y; ax[i][2] = v.z; ax[i][3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&sh_ac[tx + j * 16][kq * 4]);
                unsigned bw[4] = {v.x, v.y, v.z, v.w};   // one B vector live at a time
                #pragma unroll
                for (int i = 0; i < TM; i++)
                    #pragma unroll
                    for (int q = 0; q < 4; q++)
                        acc[i][j] = __dp4a((int)ax[i][q], (int)bw[q], acc[i][j]);
            }
        }
        __syncthreads();
    }

    float scale = s_o * s_a;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int m = m0 + ty + i * 16;
        if (m >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int n = n0 + tx + j * 16;
            if (n >= N) continue;
            long idx = (long)m * N + n;
            if (acc_out) acc_out[idx] = acc[i][j];
            out[idx] = (float)acc[i][j] * scale;
        }
    }
}

void launch_dw(const signed char *d_o, const signed char *d_a, float so, float sa,
                   int M, int N, int T, int *d_acc, float *d_out)
{
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_dw_kernel<<<grid, block>>>(d_o, d_a, so, sa, M, N, T, d_acc, d_out);
}

#ifndef INTGEMM_NO_MAIN
int main(int argc, char **argv)
{
    struct Shape { int M, N, T; const char *name; };
    Shape shapes[] = {
        {2048, 512, 4096, "ffn_up  dW (2048x512, T=4096)"},
        {1536, 512, 4096, "qkv     dW (1536x512, T=4096)"},
        { 517, 259,  400, "tail    dW (517x259, T=400)"},
    };
    const bool verify_only = (argc > 1 && strcmp(argv[1], "--verify-only") == 0);
    int rc = 0;

    for (int si = 0; si < 3; si++) {
        int M = shapes[si].M, N = shapes[si].N, T = shapes[si].T;
        size_t no = (size_t)M * N;
        int Tv = (si == 2) ? T : 1024;   // exact CPU replay uses a smaller token block

        std::vector<signed char> ho((size_t)Tv * M), ha((size_t)Tv * N);
        srand(4242 + si);
        for (size_t q = 0; q < ho.size(); q++) ho[q] = (signed char)((rand() % 255) - 127);
        for (size_t q = 0; q < ha.size(); q++) ha[q] = (signed char)((rand() % 255) - 127);
        float so = 0.0031f, sa = 0.0027f;

        signed char *d_o; signed char *d_a; int *d_acc; float *d_out;
        CHECK(cudaMalloc(&d_o, (size_t)T * M)); CHECK(cudaMalloc(&d_a, (size_t)T * N));
        CHECK(cudaMalloc(&d_acc, no * sizeof(int))); CHECK(cudaMalloc(&d_out, no * sizeof(float)));
        CHECK(cudaMemcpy(d_o, ho.data(), (size_t)Tv * M, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_a, ha.data(), (size_t)Tv * N, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_acc, 0, no * sizeof(int)));

        launch_dw(d_o, d_a, so, sa, M, N, Tv, d_acc, d_out);
        CHECK(cudaDeviceSynchronize());

        std::vector<int> hacc(no); std::vector<float> hout(no);
        CHECK(cudaMemcpy(hacc.data(), d_acc, no * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hout.data(), d_out, no * sizeof(float), cudaMemcpyDeviceToHost));

        long bad_int = 0, bad_fp = 0;
        double max_rel = 0.0;
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                int ref = 0;
                for (int t = 0; t < Tv; t++)
                    ref += (int)ho[(size_t)t * M + i] * (int)ha[(size_t)t * N + j];
                long idx = (long)i * N + j;
                if (hacc[idx] != ref) bad_int++;
                double want = (double)ref * so * sa;
                double rel = fabs(want - hout[idx]) / std::max(1e-30, fabs(want));
                if (!(rel <= 1e-6)) { bad_fp++; max_rel = std::max(max_rel, rel); }
            }
        printf("%-36s int32 exact: %s (%ld/%zu) | scaled: %s (max rel %.2e)\n",
               shapes[si].name, bad_int ? "FAIL" : "OK", bad_int, no,
               bad_fp ? "FAIL" : "OK", max_rel);
        if (bad_int || bad_fp) rc = 1;

        if (si == 0 && !verify_only) {
            double macs = (double)M * N * T;
            int reps = (int)std::max(8.0, ceil(8e-3 * 4.13e12 / macs));
            std::vector<float> samples;
            for (int run = 0; run < 5; run++) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0);
                for (int r = 0; r < reps; r++) launch_dw(d_o, d_a, so, sa, M, N, T, nullptr, d_out);
                cudaEventRecord(e1); CHECK(cudaEventSynchronize(e1));
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                samples.push_back(ms);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            std::sort(samples.begin(), samples.end());
            float med = samples[2];
            double tmac = macs * reps / (med * 1e-3) / 1e12;
            printf("throughput (median of 5): %.2f T-MAC/s (forward GEMM: 4.13) "
                   "[min %.2f max %.2f ms, %d reps]\n", tmac, samples[0], samples[4], reps);
        }
        cudaFree(d_o); cudaFree(d_a); cudaFree(d_acc); cudaFree(d_out);
    }
    printf("%s\n", rc ? "RESULT: FAIL" : "VERIFY OK");
    return rc;
}
#endif  // INTGEMM_NO_MAIN

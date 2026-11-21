// Fused causal attention for fp32, 64-dim heads: the hand-written replacement for torch's SDPA.
//
// torch already skips the causal triangle (8.55 ms fwd+bwd at (8,8,512,64) against 13.79
// non-causal), but its backward only reaches 0.29 T-MAC/s of the 0.94 T-MAC/s fp32 ceiling because
// it writes the score matrix to global memory. This kernel keeps scores in shared memory.
//
// Tiling: BR=64 query rows x BC=32 key columns, one block per (q tile, batch*head), 128 threads laid
// out as 16 row groups x 8 column groups. A thread owns 4 rows x 4 columns of S and 4 rows x 8
// columns of the output, so an inner step of the score GEMM is 8 shared loads for 16 MACs.
#include <cuda_runtime.h>

#define HD 64
#define BR 64
#define BC 32
#define NTH 128
#define PAD 4

#define EXPORT extern "C" __declspec(dllexport)

__device__ __forceinline__ float warp_max8(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 8));
    return v;
}

__device__ __forceinline__ float warp_sum8(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 8);
    return v;
}

// q, k, v, o: (bh, T, HD) contiguous. lse: (bh, T) = log of the softmax denominator, for backward.
__global__ void attn_fwd_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                const float *__restrict__ v, float *__restrict__ o,
                                float *__restrict__ lse, int T, float scale,
                                float *__restrict__ dbg, int dbg_qt,
                                float *__restrict__ dbg2) {
    __shared__ float Qs[BR][HD + PAD];
    __shared__ float Ks[BC][HD + PAD];
    __shared__ float Vs[BC][HD + PAD];
    __shared__ float Ss[BR][BC + 1];
    __shared__ float Ms[BR];
    __shared__ float Ls[BR];

    const int tid = threadIdx.x;
    const int tr = tid >> 3;      // 0..15 -> rows 4*tr .. 4*tr+3
    const int tc = tid & 7;       // 0..7  -> S cols 4*tc.., O cols 8*tc..
    const int q0 = blockIdx.x * BR;
    const long base = (long)blockIdx.y * T * HD;

    for (int i = tid; i < BR * HD; i += NTH) {
        const int r = i / HD, d = i % HD;
        Qs[r][d] = (q0 + r < T) ? q[base + (long)(q0 + r) * HD + d] : 0.0f;
    }
    if (tid < BR) {
        Ms[tid] = -INFINITY;
        Ls[tid] = 0.0f;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const int ktiles = (q0 + BR + BC - 1) / BC;
    for (int kt = 0; kt < ktiles; ++kt) {
        const int k0 = kt * BC;
        for (int i = tid; i < BC * HD; i += NTH) {
            const int r = i / HD, d = i % HD;
            const bool in = k0 + r < T;
            Ks[r][d] = in ? k[base + (long)(k0 + r) * HD + d] : 0.0f;
            Vs[r][d] = in ? v[base + (long)(k0 + r) * HD + d] : 0.0f;
        }
        __syncthreads();

        float mrow[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * tr + rr;
            const int tq = q0 + r;
            float s[4];
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) s[cc] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float qv = Qs[r][d];
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) s[cc] = fmaf(qv, Ks[4 * tc + cc][d], s[cc]);
            }
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const int tk = k0 + 4 * tc + cc;
                Ss[r][4 * tc + cc] = (tk <= tq && tq < T) ? s[cc] * scale : -INFINITY;
            }
            float m = -INFINITY;
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) m = fmaxf(m, Ss[r][4 * tc + cc]);
            mrow[rr] = warp_max8(m);
        }
        __syncthreads();
        if (dbg != nullptr && blockIdx.y == 0 && blockIdx.x == dbg_qt) {
            for (int i = tid; i < BR * BC; i += NTH) dbg[(long)(kt * BR + i / BC) * BC + i % BC] = Ss[i / BC][i % BC];
        }

        // Every thread reads the previous running max before any of them rewrites it.
        float corr[4];
        float lsum[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * tr + rr;
            const bool live = mrow[rr] > -INFINITY;
            // The running max is the reference point for BOTH the old accumulation and this tile.
            // Using the tile max instead leaves Ls in the last tile's frame while Ms holds the global
            // one, which corrupts lse (the output ratio itself stays consistent, so the bug hid there).
            const float mnew = fmaxf(Ms[r], mrow[rr]);
            corr[rr] = live ? __expf(Ms[r] - mnew) : 1.0f;
            float l = 0.0f;
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                const float p = live ? __expf(Ss[r][4 * tc + cc] - mnew) : 0.0f;
                Ss[r][4 * tc + cc] = p;
                l += p;
            }
            lsum[rr] = warp_sum8(l);  // every lane must reach the shuffle, live row or not
        }
        __syncthreads();
        if (tc == 0) {
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int r = 4 * tr + rr;
                Ms[r] = fmaxf(Ms[r], mrow[rr]);
                Ls[r] = Ls[r] * corr[rr] + lsum[rr];
            }
        }
        __syncthreads();

        // acc = acc * corr + P V
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * tr + rr;
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[rr][c] *= corr[rr];
#pragma unroll
            for (int kk = 0; kk < BC; ++kk) {
                const float p = Ss[r][kk];
                if (p == 0.0f) continue;
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[rr][c] = fmaf(p, Vs[kk][8 * tc + c], acc[rr][c]);
            }
        }
        __syncthreads();
    }

    float l0 = (tc == 0) ? Ls[4 * tr + 0] : 0.0f;
    float l1 = (tc == 0) ? Ls[4 * tr + 1] : 0.0f;
    float l2 = (tc == 0) ? Ls[4 * tr + 2] : 0.0f;
    float l3 = (tc == 0) ? Ls[4 * tr + 3] : 0.0f;
    l0 = __shfl_sync(0xffffffffu, l0, 0, 8);
    l1 = __shfl_sync(0xffffffffu, l1, 0, 8);
    l2 = __shfl_sync(0xffffffffu, l2, 0, 8);
    l3 = __shfl_sync(0xffffffffu, l3, 0, 8);
    const float inv[4] = {l0 > 0.0f ? 1.0f / l0 : 0.0f, l1 > 0.0f ? 1.0f / l1 : 0.0f,
                          l2 > 0.0f ? 1.0f / l2 : 0.0f, l3 > 0.0f ? 1.0f / l3 : 0.0f};
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = 4 * tr + rr;
        if (q0 + r >= T) continue;
        const float il = inv[rr];
#pragma unroll
        for (int c = 0; c < 8; ++c) o[base + (long)(q0 + r) * HD + 8 * tc + c] = acc[rr][c] * il;
    }
    if (dbg2 != nullptr && blockIdx.y == 0 && blockIdx.x == dbg_qt) {
        if (tid < BR) { dbg2[tid] = Ms[tid]; dbg2[BR + tid] = Ls[tid]; }
    }
    if (tid < BR && q0 + tid < T) {
        const float l = Ls[tid];
        lse[blockIdx.y * T + q0 + tid] = l > 0.0f ? Ms[tid] + __logf(l) : -INFINITY;
    }
}

EXPORT int attn_fwd_dev(const float *d_q, const float *d_k, const float *d_v, float *d_o,
                        float *d_lse, int B, int H, int T, float scale) {
    dim3 grid((T + BR - 1) / BR, B * H);
    attn_fwd_kernel<<<grid, NTH>>>(d_q, d_k, d_v, d_o, d_lse, T, scale, nullptr, -1, nullptr);
    return (int)cudaGetLastError();
}

EXPORT int attn_fwd_dbg_dev(const float *d_q, const float *d_k, const float *d_v, float *d_o,
                            float *d_lse, int B, int H, int T, float scale, float *d_dbg,
                            int dbg_qt, float *d_dbg2) {
    dim3 grid((T + BR - 1) / BR, B * H);
    attn_fwd_kernel<<<grid, NTH>>>(d_q, d_k, d_v, d_o, d_lse, T, scale, d_dbg, dbg_qt, d_dbg2);
    return (int)cudaGetLastError();
}

// Fused causal attention for fp32, 64-dim heads: the hand-written replacement for torch's SDPA.
//
// torch already skips the causal triangle (8.55 ms fwd+bwd at (8,8,512,64) against 13.79
// non-causal), and its forward alone runs at 0.70 T-MAC/s of the 0.94 T-MAC/s fp32 SGEMM ceiling, so
// the forward has no room. The backward does (0.38 T-MAC/s), because torch writes the score matrix
// to global memory; this kernel keeps scores in shared memory.
//
// Tiling: BR=64 query rows x BC=32 key columns, one block per (q tile, batch*head), 256 threads laid
// out as 16 row groups x 16 column groups. A thread owns 4 rows x 2 columns of S and 4 rows x 4
// columns of the output. Q and K are stored TRANSPOSED in shared memory ([dim][row]) so one inner
// step of the score GEMM is a float4 plus a float2 load for 16 MACs, and V is stored [key][dim] so
// the P V step is one float4 per row group.
#include <cuda_runtime.h>

#define HD 64
#define BR 64
#define BC 32
#define NTH 256
#define QSTRIDE 68  // (HD + 4) floats: 16-byte aligned rows, no bank conflict between row groups
#define KSTRIDE 36

#define EXPORT extern "C" __declspec(dllexport)

__device__ __forceinline__ float warp_max16(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 16));
    return v;
}

__device__ __forceinline__ float warp_sum16(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 16);
    return v;
}

// q, k, v, o: (bh, T, HD) contiguous. lse: (bh, T) = log of the softmax denominator, for backward.
__global__ void attn_fwd_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                const float *__restrict__ v, float *__restrict__ o,
                                float *__restrict__ lse, int T, float scale) {
    __shared__ float Qt[HD][QSTRIDE];  // [dim][row]
    __shared__ float Kt[HD][KSTRIDE];  // [dim][key]
    __shared__ float Vs[BC][QSTRIDE];  // [key][dim]
    __shared__ float Ss[BR][BC + 1];
    __shared__ float Ms[BR];
    __shared__ float Ls[BR];

    const int tid = threadIdx.x;
    const int tr = tid >> 4;      // 0..15 -> rows 4*tr .. 4*tr+3
    const int tc = tid & 15;      // 0..15 -> S cols 2*tc, 2*tc+1; O cols 4*tc..
    const int q0 = blockIdx.x * BR;
    const long base = (long)blockIdx.y * T * HD;

    for (int i = tid; i < BR * HD; i += NTH) {
        const int r = i / HD, d = i % HD;
        Qt[d][r] = (q0 + r < T) ? q[base + (long)(q0 + r) * HD + d] : 0.0f;
    }
    if (tid < BR) {
        Ms[tid] = -INFINITY;
        Ls[tid] = 0.0f;
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const int ktiles = (q0 + BR + BC - 1) / BC;
    for (int kt = 0; kt < ktiles; ++kt) {
        const int k0 = kt * BC;
        for (int i = tid; i < BC * HD; i += NTH) {
            const int r = i / HD, d = i % HD;
            const bool in = k0 + r < T;
            Kt[d][r] = in ? k[base + (long)(k0 + r) * HD + d] : 0.0f;
            Vs[r][d] = in ? v[base + (long)(k0 + r) * HD + d] : 0.0f;
        }
        __syncthreads();

        float mrow[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * tr + rr;
            const int tq = q0 + r;
            float s[2] = {0.0f, 0.0f};
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float4 qv = *reinterpret_cast<const float4 *>(&Qt[d][4 * tr]);
                const float2 kv = *reinterpret_cast<const float2 *>(&Kt[d][2 * tc]);
                const float v0 = (rr == 0) ? qv.x : (rr == 1) ? qv.y : (rr == 2) ? qv.z : qv.w;
                s[0] = fmaf(v0, kv.x, s[0]);
                s[1] = fmaf(v0, kv.y, s[1]);
            }
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int tk = k0 + 2 * tc + cc;
                Ss[r][2 * tc + cc] = (tk <= tq && tq < T) ? s[cc] * scale : -INFINITY;
            }
            mrow[rr] = warp_max16(fmaxf(Ss[r][2 * tc], Ss[r][2 * tc + 1]));
        }
        __syncthreads();

        // The running max is the reference point for BOTH the old accumulation and this tile. Using
        // the tile max instead leaves Ls in the last tile's frame while Ms holds the global one,
        // which corrupts lse (the output ratio itself stays consistent, so the bug hides there).
        float corr[4];
        float lsum[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * tr + rr;
            const bool live = mrow[rr] > -INFINITY;
            const float mnew = fmaxf(Ms[r], mrow[rr]);
            corr[rr] = live ? __expf(Ms[r] - mnew) : 1.0f;  // a dead tile leaves the accumulator alone
            float l = 0.0f;
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const float p = live ? __expf(Ss[r][2 * tc + cc] - mnew) : 0.0f;
                Ss[r][2 * tc + cc] = p;
                l += p;
            }
            lsum[rr] = warp_sum16(l);  // every lane must reach the shuffle, live row or not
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
            for (int c = 0; c < 4; ++c) acc[rr][c] *= corr[rr];
#pragma unroll
            for (int kk = 0; kk < BC; ++kk) {
                const float p = Ss[r][kk];
                const float4 vv = *reinterpret_cast<const float4 *>(&Vs[kk][4 * tc]);
                acc[rr][0] = fmaf(p, vv.x, acc[rr][0]);
                acc[rr][1] = fmaf(p, vv.y, acc[rr][1]);
                acc[rr][2] = fmaf(p, vv.z, acc[rr][2]);
                acc[rr][3] = fmaf(p, vv.w, acc[rr][3]);
            }
        }
        __syncthreads();
    }

    float l0 = (tc == 0) ? Ls[4 * tr + 0] : 0.0f;
    float l1 = (tc == 0) ? Ls[4 * tr + 1] : 0.0f;
    float l2 = (tc == 0) ? Ls[4 * tr + 2] : 0.0f;
    float l3 = (tc == 0) ? Ls[4 * tr + 3] : 0.0f;
    l0 = __shfl_sync(0xffffffffu, l0, 0, 16);
    l1 = __shfl_sync(0xffffffffu, l1, 0, 16);
    l2 = __shfl_sync(0xffffffffu, l2, 0, 16);
    l3 = __shfl_sync(0xffffffffu, l3, 0, 16);
    const float inv[4] = {l0 > 0.0f ? 1.0f / l0 : 0.0f, l1 > 0.0f ? 1.0f / l1 : 0.0f,
                          l2 > 0.0f ? 1.0f / l2 : 0.0f, l3 > 0.0f ? 1.0f / l3 : 0.0f};
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = 4 * tr + rr;
        if (q0 + r >= T) continue;
        float4 ov = make_float4(acc[rr][0] * inv[rr], acc[rr][1] * inv[rr], acc[rr][2] * inv[rr],
                                acc[rr][3] * inv[rr]);
        *reinterpret_cast<float4 *>(&o[base + (long)(q0 + r) * HD + 4 * tc]) = ov;
    }
    if (tid < BR && q0 + tid < T) {
        const float l = Ls[tid];
        lse[blockIdx.y * T + q0 + tid] = l > 0.0f ? Ms[tid] + __logf(l) : -INFINITY;
    }
}

EXPORT int attn_fwd_dev(const float *d_q, const float *d_k, const float *d_v, float *d_o,
                        float *d_lse, int B, int H, int T, float scale) {
    dim3 grid((T + BR - 1) / BR, B * H);
    attn_fwd_kernel<<<grid, NTH>>>(d_q, d_k, d_v, d_o, d_lse, T, scale);
    return (int)cudaGetLastError();
}

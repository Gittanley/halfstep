// trainer/csrc/intgemm.cu -- C ABI around the three verified integer GEMMs.
//
// The kernels are not copied here. This file includes the standalone measurement programs with
// INTGEMM_NO_MAIN defined, so the library a Python caller uses is bit-for-bit the same source
// that bench/ and tests/ verify against an exact CPU integer replay. Duplicating the kernels
// into a library file is how the two would drift apart.
//
// All three take HOST pointers and do their own device transfers. That is the correct first
// step: the question being answered is "does the wired path compute the same integers", not
// "how fast is it". Pipeline overlap is a separate, later optimisation.
//
//   forward : C[m,n] = sum_k x_q[m,k] * w_q[k,n]                x_q (M,K) int8,
//             w_q (N,K/4) uint8 ternary codes, out = acc * s_x[m] * gamma[n]
//   dw      : dW[m,n] = sum_t dOut[t,m] * act[t,n]             both int8 and TOKEN-MAJOR,
//             dOut (T,M), act (T,N); out = acc * s_o * s_a
//   dx      : dX[m,n] = sum_k dOut[m,k] * w_q.T[k,n]           dOut int8, codes_T (N,K/4),
//             out[m,n] = acc * s_o[m]; the caller folds gamma into dOut before quantising
#include <cstring>
#include <cuda_runtime.h>

#define INTGEMM_NO_MAIN
#include "gemm_dp4a.cu"
#include "gemm_dw.cu"
#include "gemm_dx.cu"
#include "gemm_dw_f32.cu"
#include "intchain.cu"
#include "inttrain.cu"

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Dev {
    void *p = nullptr;
    ~Dev() { if (p) cudaFree(p); }
    int get(size_t bytes) {
        if (bytes == 0) return 0;
        return cudaMalloc(&p, bytes) == cudaSuccess ? 0 : 1;
    }
};

int copy_in(void *dst, const void *src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : 1;
}

int copy_out(void *dst, const void *src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : 1;
}

const char *last_error_text() { return cudaGetErrorString(cudaGetLastError()); }

}  // namespace

EXPORT int intgemm_forward(const signed char *h_x, const unsigned char *h_codes,
                           const float *h_sx, const float *h_gamma,
                           int M, int N, int K, float *h_out)
{
    if (K % 4 || M <= 0 || N <= 0 || K <= 0) return 1;
    const size_t nx = (size_t)M * K, nw = (size_t)N * (K / 4), no = (size_t)M * N;

    Dev dx, dc, dsx, dg, dout;
    if (dx.get(nx) || dc.get(nw) || dsx.get(M * sizeof(float)) ||
        dg.get(N * sizeof(float)) || dout.get(no * sizeof(float))) return 2;
    if (copy_in(dx.p, h_x, nx) || copy_in(dc.p, h_codes, nw) ||
        copy_in(dsx.p, h_sx, M * sizeof(float)) || copy_in(dg.p, h_gamma, N * sizeof(float)))
        return 3;

    launch_fwd((const signed char *)dx.p, (const unsigned char *)dc.p,
               (const float *)dsx.p, (const float *)dg.p, M, N, K, nullptr,
               (float *)dout.p);
    if (cudaGetLastError() != cudaSuccess) return 4;
    if (cudaDeviceSynchronize() != cudaSuccess) return 5;
    if (copy_out(h_out, dout.p, no * sizeof(float))) return 6;
    return 0;
}

EXPORT int intgemm_dw(const signed char *h_do, const signed char *h_act, float s_o, float s_a,
                      int M, int N, int T, float *h_out)
{
    if (T % 4 || M <= 0 || N <= 0) return 1;
    const size_t ndo = (size_t)M * T, nac = (size_t)N * T, no = (size_t)M * N;

    Dev ddo, dac, dout;
    if (ddo.get(ndo) || dac.get(nac) || dout.get(no * sizeof(float))) return 2;
    if (copy_in(ddo.p, h_do, ndo) || copy_in(dac.p, h_act, nac)) return 3;

    launch_dw((const signed char *)ddo.p, (const signed char *)dac.p, s_o, s_a,
              M, N, T, nullptr, (float *)dout.p);
    if (cudaGetLastError() != cudaSuccess) return 4;
    if (cudaDeviceSynchronize() != cudaSuccess) return 5;
    if (copy_out(h_out, dout.p, no * sizeof(float))) return 6;
    return 0;
}

EXPORT int intgemm_dx(const signed char *h_do, const unsigned char *h_codes_t,
                      const float *h_so, int M, int N, int K, float *h_out)
{
    if (K % 4 || M <= 0 || N <= 0) return 1;
    const size_t ndo = (size_t)M * K, nc = (size_t)N * (K / 4), no = (size_t)M * N;

    Dev ddo, dc, dso, dout;
    if (ddo.get(ndo) || dc.get(nc) || dso.get(M * sizeof(float)) ||
        dout.get(no * sizeof(float))) return 2;
    if (copy_in(ddo.p, h_do, ndo) || copy_in(dc.p, h_codes_t, nc) ||
        copy_in(dso.p, h_so, M * sizeof(float))) return 3;

    launch_dx((const signed char *)ddo.p, (const unsigned char *)dc.p,
              (const float *)dso.p, M, N, K, nullptr, (float *)dout.p);
    if (cudaGetLastError() != cudaSuccess) return 4;
    if (cudaDeviceSynchronize() != cudaSuccess) return 5;
    if (copy_out(h_out, dout.p, no * sizeof(float))) return 6;
    return 0;
}

// Per-tensor quantisation for the wgrad GEMM, which sums over tokens so a per-row scale cannot be
// factored out. Two launches: max first, then quantise with the SAME scale. Mixing a per-row code
// with a per-tensor scale (the first version of this) reweights rows by up to the ratio of their
// maxima: measured +0.5 nats on the real model.
// Scalar forms are kept as the fallback for N % 4 != 0. The vectorised forms are bit-exact against
// them (benched in bench/qvec.cu) and 1.3-2x faster, which matters because these run ~12-16 times
// per step: 129 ms of a 991 ms step at batch 32.
__global__ void qmax_rows_scalar(const float * __restrict__ x, const float * __restrict__ gamma,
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
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        atomicMax((int *)s_max, __float_as_int(m > 0.f ? m / 127.f : 1.f));
    }
}

__global__ void qmax_rows4_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                                  float * __restrict__ s_max, int M, int N)
{
    __shared__ float warp_max[32];
    const int row = blockIdx.x;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    const float4 *gr = reinterpret_cast<const float4 *>(gamma);
    const int per = (n4 + blockDim.x - 1) / blockDim.x;
    float mx = 0.f;
    for (int j = 0; j < per && j < 8; j++) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < n4) {
            float4 v = xr[i];
            if (gr) {
                const float4 g = gr[i];
                v.x *= g.x; v.y *= g.y; v.z *= g.z; v.w *= g.w;
            }
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        atomicMax((int *)s_max, __float_as_int(m > 0.f ? m / 127.f : 1.f));
    }
}

__global__ void qfixed_scalar(const float * __restrict__ x, const float * __restrict__ d_scale,
                              signed char * __restrict__ q, float * __restrict__ s, int M, int N)
{
    const float scale = *d_scale;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const int row = blockIdx.x;
    const float *xr = x + (size_t)row * N;
    if (threadIdx.x == 0) s[row] = scale;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int iv = __float2int_rn(xr[i] * inv);
        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        q[(size_t)row * N + i] = (signed char)iv;
    }
}

__global__ void qfixed4_kernel(const float * __restrict__ x, const float * __restrict__ d_scale,
                               signed char * __restrict__ q, float * __restrict__ s, int M, int N)
{
    const float scale = *d_scale;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const int row = blockIdx.x;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    int *qw = reinterpret_cast<int *>(q + (size_t)row * N);
    if (threadIdx.x == 0) s[row] = scale;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        int c0 = __float2int_rn(v.x * inv), c1 = __float2int_rn(v.y * inv);
        int c2 = __float2int_rn(v.z * inv), c3 = __float2int_rn(v.w * inv);
        c0 = max(-127, min(127, c0)); c1 = max(-127, min(127, c1));
        c2 = max(-127, min(127, c2)); c3 = max(-127, min(127, c3));
        qw[i] = (c0 & 0xff) | ((c1 & 0xff) << 8) | ((c2 & 0xff) << 16) | ((c3 & 0xff) << 24);
    }
}

// Four rows per block, 64 threads per row. The one-block-per-row form launched M tiny blocks (a
// 2048x512 weight is 2048 blocks of 8 KB each) and measured 8.1 ms of a 1,026 ms step; this reads
// the same bytes with a quarter of the blocks. The old form also stopped after 8*blockDim floats,
// which silently under-read any row wider than 8192 -- this one covers all of N.
template <int RB>
__global__ void qmax_rows_multi_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                                       float * __restrict__ s_max, int M, int N)
{
    const int per_row = blockDim.x / RB;
    const int wid = threadIdx.x / per_row;
    const int lane = threadIdx.x % per_row;
    const int row = blockIdx.x * RB + wid;
    if (row >= M) return;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    const float4 *gr = gamma ? reinterpret_cast<const float4 *>(gamma) : nullptr;
    float mx = 0.f;
    for (int i = lane; i < n4; i += per_row) {
        float4 v = xr[i];
        if (gr) {
            const float4 g = gr[i];
            v.x *= g.x; v.y *= g.y; v.z *= g.z; v.w *= g.w;
        }
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smem[RB * (256 / 32)];
    const int wsub = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smem[wsub] = mx;
    __syncthreads();
    if (lane == 0) {
        const int w0 = wid * (per_row >> 5);
        float m = 0.f;
        for (int w = w0; w < w0 + (per_row >> 5); w++) m = fmaxf(m, smem[w]);
        atomicMax((int *)s_max, __float_as_int(m > 0.f ? m / 127.f : 1.f));
    }
}

template <int RB>
__global__ void qfixed_rows_multi_kernel(const float * __restrict__ x, const float * __restrict__ d_scale,
                                         signed char * __restrict__ q, float * __restrict__ s, int M, int N)
{
    const float scale = *d_scale;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const int per_row = blockDim.x / RB;
    const int wid = threadIdx.x / per_row;
    const int lane = threadIdx.x % per_row;
    const int row = blockIdx.x * RB + wid;
    if (row >= M) return;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    int *qw = reinterpret_cast<int *>(q + (size_t)row * N);
    if (lane == 0) s[row] = scale;
    for (int i = lane; i < n4; i += per_row) {
        const float4 v = xr[i];
        int c0 = __float2int_rn(v.x * inv), c1 = __float2int_rn(v.y * inv);
        int c2 = __float2int_rn(v.z * inv), c3 = __float2int_rn(v.w * inv);
        c0 = max(-127, min(127, c0)); c1 = max(-127, min(127, c1));
        c2 = max(-127, min(127, c2)); c3 = max(-127, min(127, c3));
        qw[i] = (c0 & 0xff) | ((c1 & 0xff) << 8) | ((c2 & 0xff) << 16) | ((c3 & 0xff) << 24);
    }
}

EXPORT int intqmax_dev(const float *d_x, const float *d_gamma, float *d_s_max, int M, int N)
{
    if (M <= 0 || N <= 0 || !d_x || !d_s_max) return 1;
    if ((N & 3) == 0 && M >= 4) qmax_rows_multi_kernel<4><<<(M + 3) / 4, 256>>>(d_x, d_gamma, d_s_max, M, N);
    else if ((N & 3) == 0) qmax_rows4_kernel<<<M, 256>>>(d_x, d_gamma, d_s_max, M, N);
    else              qmax_rows_scalar<<<M, 256>>>(d_x, d_gamma, d_s_max, M, N);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

EXPORT int intqfixed_dev(const float *d_x, const float *d_scale, signed char *d_q, float *d_s,
                         int M, int N)
{
    if (M <= 0 || N <= 0 || !d_x || !d_q || !d_scale) return 1;
    if ((N & 3) == 0 && M >= 4) qfixed_rows_multi_kernel<4><<<(M + 3) / 4, 256>>>(d_x, d_scale, d_q, d_s, M, N);
    else if ((N & 3) == 0) qfixed4_kernel<<<M, 256>>>(d_x, d_scale, d_q, d_s, M, N);
    else              qfixed_scalar<<<M, 256>>>(d_x, d_scale, d_q, d_s, M, N);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// One kernel for "quantise a 2-D float tensor to int8, per-row absmax, optionally times gamma".
// This is the translation layer the integer GEMM needs at every boundary. Doing it with torch
// elementwise ops cost 183 ms of a 376 ms step (profiled: 963 + 4x480 elementwise launches plus
// 13 ms of reductions); this replaces all of it with one launch.
__global__ void qacts_rows_scalar(const float * __restrict__ x, const float * __restrict__ gamma,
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
        // the reciprocal goes back through shared memory, not through the global write above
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

__global__ void qacts_rows4_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                                   signed char * __restrict__ q, float * __restrict__ s,
                                   float * __restrict__ s_max, int M, int N)
{
    __shared__ float warp_max[32];
    const int row = blockIdx.x;
    const int n4 = N >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (size_t)row * N);
    const float4 *gr = reinterpret_cast<const float4 *>(gamma);
    const int per = (n4 + blockDim.x - 1) / blockDim.x;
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

EXPORT int intqacts_dev(const float *d_x, const float *d_gamma, signed char *d_q, float *d_s,
                        float *d_s_max, int M, int N)
{
    if (M <= 0 || N <= 0 || !d_x || !d_q || !d_s) return 1;
    if ((N & 3) == 0) qacts_rows4_kernel<<<M, 256>>>(d_x, d_gamma, d_q, d_s, d_s_max, M, N);
    else              qacts_rows_scalar<<<M, 256>>>(d_x, d_gamma, d_q, d_s, d_s_max, M, N);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// Device-pointer path: no host staging at all. These are the entry points a torch autograd
// Function uses, because torch already owns device tensors and copying them home per layer is
// what made the host-copy wrappers useless at step scale (see docs/MEASURED.md).
EXPORT int intgemm_forward_dev(const signed char *d_x, const unsigned char *d_codes,
                               const float *d_sx, const float *d_gamma,
                               int M, int N, int K, float *d_out)
{
    if (K % 4 || M <= 0 || N <= 0 || K <= 0 || !d_x || !d_codes || !d_sx || !d_gamma || !d_out)
        return 1;
    launch_fwd(d_x, d_codes, d_sx, d_gamma, M, N, K, nullptr, d_out);
    // no sync here: torch already serialises the stream, and a sync per kernel was 2-4x of the
    // saved GEMM time. Launch errors are still returned; compute errors surface on the next op.
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

EXPORT int intgemm_dw_dev(const signed char *d_do, const signed char *d_act,
                          float s_o, float s_a, int M, int N, int T, float *d_out)
{
    if (T % 4 || M <= 0 || N <= 0 || !d_do || !d_act || !d_out) return 1;
    launch_dw(d_do, d_act, s_o, s_a, M, N, T, nullptr, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

EXPORT int intgemm_dx_dev(const signed char *d_do, const unsigned char *d_codes_t,
                          const float *d_so, int M, int N, int K, float *d_out)
{
    if (K % 4 || M <= 0 || N <= 0 || !d_do || !d_codes_t || !d_so || !d_out) return 1;
    launch_dx(d_do, d_codes_t, d_so, M, N, K, nullptr, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// int8-weight entry points: the head and the embedding ship as int8 per row, not ternary.
EXPORT int intgemm_forward8_dev(const signed char *d_x, const signed char *d_w8,
                                const float *d_sx, const float *d_gamma,
                                int M, int N, int K, float *d_out)
{
    if (K % 4 || M <= 0 || N <= 0 || !d_x || !d_w8 || !d_sx || !d_gamma || !d_out) return 1;
    launch_fwd8(d_x, d_w8, d_sx, d_gamma, M, N, K, nullptr, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

EXPORT int intgemm_dx8_dev(const signed char *d_do, const signed char *d_w8,
                           const float *d_so, int M, int N, int K, float *d_out)
{
    if (K % 4 || M <= 0 || N <= 0 || !d_do || !d_w8 || !d_so || !d_out) return 1;
    launch_dx8(d_do, d_w8, d_so, M, N, K, nullptr, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

EXPORT const char *intgemm_last_error(void) { return last_error_text(); }

// --- Task I8 follow-up: does a real integer GEMM overlap a real float GEMM? -------------------
//
// Everything stays device-resident here: the question is whether the two pipes fill each other's
// stalls, not how fast host transfers are. streamed=0 runs both on the default stream (serial),
// streamed=1 puts them on two non-blocking streams. Each mode is timed with events recorded ON the
// streams that carry the work, and the pair's wall time is the later of the two.
EXPORT int intgemm_bench_pair(int M, int N, int K, int T, int reps, int streamed, float *h_ms)
{
    if (K % 4 || M <= 0 || N <= 0 || K <= 0 || T <= 0 || reps <= 0) return 1;

    const size_t n_x = (size_t)M * K;              // int8 activations
    const size_t n_c = (size_t)N * (K / 4);        // ternary codes
    const size_t n_o = (size_t)M * N;
    const size_t n_do = (size_t)T * M;             // token-major dOut, float32
    const size_t n_ac = (size_t)T * N;             // token-major activations, float32

    Dev dx, dc, dsx, dg, dout, ddo, dac, dw;
    if (dx.get(n_x) || dc.get(n_c) || dsx.get(M * sizeof(float)) || dg.get(N * sizeof(float)) ||
        dout.get(n_o * sizeof(float)) ||
        ddo.get(n_do * sizeof(float)) || dac.get(n_ac * sizeof(float)) ||
        dw.get(n_o * sizeof(float))) return 2;

    // deterministic operands: 1/-1 ternary lanes and a small dense fill, so neither GEMM sees zeros
    std::vector<signed char> x(n_x);
    std::vector<unsigned char> codes(n_c);
    std::vector<float> sx(M, 1.0f), gamma(N, 1.0f), fdo(n_do), fac(n_ac);
    for (size_t i = 0; i < n_x; i++) x[i] = (signed char)((i % 7) - 3);
    for (size_t i = 0; i < n_c; i++) codes[i] = (unsigned char)(i * 37u);   // random ternary bits
    for (size_t i = 0; i < n_do; i++) fdo[i] = (float)((i % 13) - 6) * 0.01f;
    for (size_t i = 0; i < n_ac; i++) fac[i] = (float)((i % 11) - 5) * 0.01f;

    if (copy_in(dx.p, x.data(), n_x) || copy_in(dc.p, codes.data(), n_c) ||
        copy_in(dsx.p, sx.data(), M * sizeof(float)) || copy_in(dg.p, gamma.data(), N * sizeof(float)) ||
        copy_in(ddo.p, fdo.data(), n_do * sizeof(float)) ||
        copy_in(dac.p, fac.data(), n_ac * sizeof(float))) return 3;

    signed char *px = (signed char *)dx.p;
    unsigned char *pc = (unsigned char *)dc.p;
    float *psx = (float *)dsx.p, *pg = (float *)dg.p;
    float *pfout = (float *)dout.p, *pdo = (float *)ddo.p, *pac = (float *)dac.p, *pdw = (float *)dw.p;

    if (streamed == 0) {
        cudaEvent_t e0, e1;
        if (cudaEventCreate(&e0) || cudaEventCreate(&e1)) return 4;
        launch_fwd(px, pc, psx, pg, M, N, K, (int *)nullptr, pfout);
        launch_dw_f32(pdo, pac, M, N, T, pdw);
        if (cudaDeviceSynchronize() != cudaSuccess) return 5;
        cudaEventRecord(e0);
        for (int r = 0; r < reps; r++) {
            launch_fwd(px, pc, psx, pg, M, N, K, (int *)nullptr, pfout);
            launch_dw_f32(pdo, pac, M, N, T, pdw);
        }
        cudaEventRecord(e1);
        if (cudaDeviceSynchronize() != cudaSuccess) return 6;
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        *h_ms = ms / (float)reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return 0;
    }

    cudaStream_t s1, s2;
    if (cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) ||
        cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)) return 7;
    cudaEvent_t a1, b1, a2, b2;
    if (cudaEventCreate(&a1) || cudaEventCreate(&b1) || cudaEventCreate(&a2) ||
        cudaEventCreate(&b2)) return 8;

    launch_fwd(px, pc, psx, pg, M, N, K, (int *)nullptr, pfout, s1);
    launch_dw_f32(pdo, pac, M, N, T, pdw, s2);
    if (cudaDeviceSynchronize() != cudaSuccess) return 9;

    cudaEventRecord(a1, s1);
    cudaEventRecord(a2, s2);
    for (int r = 0; r < reps; r++) {
        launch_fwd(px, pc, psx, pg, M, N, K, (int *)nullptr, pfout, s1);
        launch_dw_f32(pdo, pac, M, N, T, pdw, s2);
    }
    cudaEventRecord(b1, s1);
    cudaEventRecord(b2, s2);
    if (cudaStreamSynchronize(s1) != cudaSuccess || cudaStreamSynchronize(s2) != cudaSuccess)
        return 10;
    float t1 = 0.f, t2 = 0.f;
    cudaEventElapsedTime(&t1, a1, b1);
    cudaEventElapsedTime(&t2, a2, b2);
    *h_ms = ((t1 > t2 ? t1 : t2) / (float)reps);
    cudaEventDestroy(a1); cudaEventDestroy(b1); cudaEventDestroy(a2); cudaEventDestroy(b2);
    cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    return 0;
}

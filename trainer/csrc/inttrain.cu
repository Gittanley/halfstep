// trainer/csrc/inttrain.cu -- handle-based integer layer: allocate once, run device-side.
//
// Why this exists, measured: the per-call entry points in intgemm.cu cudaMalloc and free their
// buffers on every invocation and copy pageable memory both ways, so a 512 x 8192 x 64 forward GEMM
// took 11.65 ms against 0.065 ms of compute - 180x overhead, 0.55% efficiency. A prototype step spent
// 135 ms in forward/backward and 43 ms in the optimiser to move 512 tokens.
//
// This keeps the ternary codes, gamma, activations and both scales device-resident for the lifetime
// of a handle, stages transfers through page-locked memory, and moves only what the caller needs:
// the float output of forward, and the float dX/dW of backward.
//
// The kernels are the same verified ones: this file includes gemm_dp4a.cu / gemm_dw.cu / gemm_dx.cu
// through intgemm.cu, so there is no second copy to drift.
//
//   handle      = one IntLinear's device state (N outputs x K inputs, max M tokens)
//   il_set_weights   uploads packed forward codes, packed transposed codes, gamma
//   il_forward       uploads int8 activations + per-token scale, returns float (M, N)
//   il_backward      uploads int8 dOut + scale, keeps x from forward, returns float dX (M, K) and dW (N, K)
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

#if defined(_WIN32)
#define EXPORT_ITT extern "C" __declspec(dllexport)
#else
#define EXPORT_ITT extern "C" __attribute__((visibility("default")))
#endif

struct IntLayer {
    int N = 0, K = 0, maxM = 0;
    bool weights_set = false;            // an unweighted handle reads uninitialised codes
    // device
    unsigned char *d_codes = nullptr;    // (N, K/4) forward ternary codes
    unsigned char *d_codes_t = nullptr;  // (K, N/4) transposed codes for dX
    float *d_gamma = nullptr;            // (N,)
    signed char *d_x = nullptr;          // (maxM, K) activations from the last forward
    signed char *d_dy = nullptr;         // (maxM, N) dOut for backward
    float *d_sx = nullptr;               // (maxM,) per-token activation scale
    float *d_dy_f = nullptr;             // (maxM, N) float dOut, staged for on-device quantisation
    float *h_dy_f = nullptr;
    float *d_s_max = nullptr;            // single float: per-tensor scale for dW
    float s_a = 1.f;                     // per-tensor activation scale from the last forward
    float *d_dgamma = nullptr;           // (N,) gradient of the per-channel scale
    float *d_mg = nullptr;               // (N,) AdamW moments for the scale
    float *d_vg = nullptr;
    float *h_scales = nullptr;           // (maxM,) staging for per-token scales
    float *d_w = nullptr;                // (N, K) fp32 master weights
    float *d_m = nullptr;                // (N, K) AdamW first moment
    float *d_v = nullptr;                // (N, K) AdamW second moment
    float *d_xf = nullptr;               // (maxM, K) float activations, device only
    float *d_s_o = nullptr;              // (maxM,) per-token dOut scale
    float *d_out = nullptr;              // (maxM, N) forward output
    float *d_dx = nullptr;               // (maxM, K) dX
    float *d_dw = nullptr;               // (N, K) dW
    // page-locked staging
    unsigned char *h_codes = nullptr;
    unsigned char *h_codes_t = nullptr;
    float *h_gamma = nullptr;
    signed char *h_x = nullptr;
    signed char *h_dy = nullptr;
    float *h_out = nullptr;
    float *h_dx = nullptr;
    float *h_dw = nullptr;
};

static int alloc_dev(void **p, size_t bytes)
{
    if (bytes == 0) { *p = nullptr; return 0; }
    return cudaMalloc(p, bytes) == cudaSuccess ? 0 : 1;
}

static int alloc_host(void **p, size_t bytes)
{
    if (bytes == 0) { *p = nullptr; return 0; }
    return cudaHostAlloc(p, bytes, cudaHostAllocPortable) == cudaSuccess ? 0 : 1;
}

// Per-token absmax quantisation of a float matrix, on the device. The host equivalent
// (trainer/quant.quantize_acts) measured 37.7 ms on a 512 x 8192 dOut matrix, against 0.15 ms of
// GEMM behind it, so this kernel removes the dominant cost of a backward pass.
//   x     (M, N) float, optional gamma (N,) folded in first, q (M, N) int8 out, s (M,) scales out
//   s_max receives the largest per-token scale, which is the per-tensor scale dW needs
__global__ void q_acts_kernel(const float * __restrict__ x, const float * __restrict__ gamma,
                              signed char * __restrict__ q, float * __restrict__ s,
                              float * __restrict__ s_max, int M, int N)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const float *xr = x + (size_t)row * N;

    float mx = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = xr[i] * (gamma ? gamma[i] : 1.f);
        mx = fmaxf(mx, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float warp_max[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; w++) m = fmaxf(m, warp_max[w]);
        const float scale = m > 0.f ? m / 127.f : 1.f;
        s[row] = scale;
        atomicMax((int *)s_max, __float_as_int(scale));
        // hand the reciprocal back through shared memory. Reading the block's own global write
        // after the barrier is not guaranteed to see it - the same pattern that corrupted the
        // ternary codes - and here it made the quantised activations depend on timing, which showed
        // up as the same seeded training run ending at 0.029 in one process and 2.827 in another.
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

EXPORT_ITT void il_free(void *vp);

EXPORT_ITT void *il_create(int N, int K, int maxM)
{
    if (N <= 0 || K <= 0 || maxM <= 0 || K % 4 || N % 4) return nullptr;
    IntLayer *h = new IntLayer();
    h->N = N; h->K = K; h->maxM = maxM;
    const size_t nc = (size_t)N * (K / 4), nct = (size_t)K * (N / 4);
    const size_t nx = (size_t)maxM * K, ny = (size_t)maxM * N, nw = (size_t)N * K;
    int bad = 0;
    bad |= alloc_dev((void **)&h->d_codes, nc);
    bad |= alloc_dev((void **)&h->d_codes_t, nct);
    bad |= alloc_dev((void **)&h->d_gamma, (size_t)N * sizeof(float));
    bad |= alloc_dev((void **)&h->d_x, nx);
    bad |= alloc_dev((void **)&h->d_dy, ny);
    bad |= alloc_dev((void **)&h->d_sx, (size_t)maxM * sizeof(float));
    bad |= alloc_dev((void **)&h->d_s_o, (size_t)maxM * sizeof(float));
    bad |= alloc_dev((void **)&h->d_dy_f, ny * sizeof(float));
    bad |= alloc_host((void **)&h->h_dy_f, ny * sizeof(float));
    bad |= alloc_dev((void **)&h->d_s_max, sizeof(float));
    bad |= alloc_dev((void **)&h->d_dgamma, (size_t)N * sizeof(float));
    bad |= alloc_dev((void **)&h->d_mg, (size_t)N * sizeof(float));
    bad |= alloc_dev((void **)&h->d_vg, (size_t)N * sizeof(float));
    bad |= alloc_host((void **)&h->h_scales, (size_t)maxM * sizeof(float));
    bad |= alloc_dev((void **)&h->d_w, (size_t)N * K * sizeof(float));
    bad |= alloc_dev((void **)&h->d_m, (size_t)N * K * sizeof(float));
    bad |= alloc_dev((void **)&h->d_v, (size_t)N * K * sizeof(float));
    bad |= alloc_dev((void **)&h->d_xf, (size_t)maxM * K * sizeof(float));
    bad |= alloc_dev((void **)&h->d_out, ny * sizeof(float));
    bad |= alloc_dev((void **)&h->d_dx, nx * sizeof(float));
    bad |= alloc_dev((void **)&h->d_dw, nw * sizeof(float));
    bad |= alloc_host((void **)&h->h_codes, nc);
    bad |= alloc_host((void **)&h->h_codes_t, nct);
    bad |= alloc_host((void **)&h->h_gamma, (size_t)N * sizeof(float));
    bad |= alloc_host((void **)&h->h_x, nx);
    bad |= alloc_host((void **)&h->h_dy, ny);
    bad |= alloc_host((void **)&h->h_out, ny * sizeof(float));
    bad |= alloc_host((void **)&h->h_dx, nx * sizeof(float));
    bad |= alloc_host((void **)&h->h_dw, nw * sizeof(float));
    if (bad) { il_free(h); return nullptr; }
    return h;
}

EXPORT_ITT int il_set_weights(void *vp, const unsigned char *codes, const unsigned char *codes_t,
                              const float *gamma)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return 1;
    const size_t nc = (size_t)h->N * (h->K / 4), nct = (size_t)h->K * (h->N / 4);
    memcpy(h->h_codes, codes, nc);
    memcpy(h->h_codes_t, codes_t, nct);
    memcpy(h->h_gamma, gamma, (size_t)h->N * sizeof(float));
    if (cudaMemcpyAsync(h->d_codes, h->h_codes, nc, cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    if (cudaMemcpyAsync(h->d_codes_t, h->h_codes_t, nct, cudaMemcpyHostToDevice) != cudaSuccess)
        return 2;
    if (cudaMemcpyAsync(h->d_gamma, h->h_gamma, (size_t)h->N * sizeof(float),
                        cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    h->weights_set = true;
    return 0;
}

EXPORT_ITT int il_forward(void *vp, const signed char *x, const float *sx, int M, float *out)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    if (!h->weights_set) return 7;       // fail loudly: uninitialised codes are not zeros
    const size_t nx = (size_t)M * h->K, ny = (size_t)M * h->N;
    memcpy(h->h_x, x, nx);
    if (cudaMemcpyAsync(h->d_x, h->h_x, nx, cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    // the scale buffer is persistent: a cudaMalloc here is the 180x overhead this file exists to remove
    if (cudaMemcpyAsync(h->d_sx, sx, (size_t)M * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) return 2;

    launch_fwd(h->d_x, h->d_codes, h->d_sx, h->d_gamma, M, h->N, h->K, nullptr, h->d_out);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(h->h_out, h->d_out, ny * sizeof(float),
                                         cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return 4;
    // out == nullptr skips the host copy: the caller reads the pinned buffer in place via il_buf.
    // That second copy measured 8.3 ms for 16 MB, which was most of the remaining overhead.
    if (out) memcpy(out, h->h_out, ny * sizeof(float));
    return 0;
}

// Address of a pinned staging buffer, so Python can read it without a second copy.
//   0 = forward output (maxM, N), 1 = dX (maxM, K), 2 = dW (N, K)
// The buffer is reused by the next call on the same handle.
// Backward from a FLOAT dOut: uploads it once, quantises per token on the device, then runs dX and
// dW. fold_gamma=1 multiplies each column by gamma first, which is the I4 contract for dX.
// Note the folded matrix is also what dW sees, matching the integer-wgrad path; the float-pipe wgrad
// that this project actually adopts is separate (gemm_dw_f32.cu).
EXPORT_ITT int il_backward_f32(void *vp, const float *dy, int M, int fold_gamma)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    const size_t ny = (size_t)M * h->N, nx = (size_t)M * h->K, nw = (size_t)h->N * h->K;

    memcpy(h->h_dy_f, dy, ny * sizeof(float));
    if (cudaMemcpyAsync(h->d_dy_f, h->h_dy_f, ny * sizeof(float),
                        cudaMemcpyHostToDevice) != cudaSuccess) return 2;

    float zero = 0.f;
    if (cudaMemcpy(h->d_s_max, &zero, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return 2;
    q_acts_kernel<<<M, 256>>>(h->d_dy_f, fold_gamma ? h->d_gamma : nullptr, h->d_dy,
                              h->d_s_o, h->d_s_max, M, h->N);
    float s_o = 0.f;
    if (cudaGetLastError() != cudaSuccess) return 4;
    if (cudaMemcpy(&s_o, h->d_s_max, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 4;

    // dW needs one scale for the activation operand too: the largest per-token scale bounds all of them
    // staged into a buffer sized for maxM: copying M scales into the N-sized gamma buffer
    // overflowed it and returned "invalid argument" while corrupting pinned host memory
    float s_a = 1.f;
    if (cudaMemcpy(h->h_scales, h->d_sx, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess) return 5;
    for (int i = 0; i < M; i++) if (h->h_scales[i] > s_a) s_a = h->h_scales[i];

    launch_dx(h->d_dy, h->d_codes_t, h->d_s_o, M, h->N, h->K, nullptr, h->d_dx);
    launch_dw(h->d_dy, h->d_x, s_o, s_a, h->N, h->K, M, nullptr, h->d_dw);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(h->h_dx, h->d_dx, nx * sizeof(float),
                                         cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(h->h_dw, h->d_dw, nw * sizeof(float),
                                         cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return 6;
    return 0;
}

// ---- device-resident chain: no host traffic between layers -------------------------------
// These are what make a whole step possible without crossing the bus. Forward input and backward
// input/output are device pointers; only the loss scalar is ever read back.

// which: 0 = forward output, 1 = dX, 2 = dW, 3 = float activation buffer, 4 = fp32 master weights
EXPORT_ITT void *il_dev_ptr(void *vp, int which)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return nullptr;
    switch (which) {
        case 0: return h->d_out;
        case 1: return h->d_dx;
        case 2: return h->d_dw;
        case 3: return h->d_xf;
        case 4: return h->d_w;
        case 5: return h->d_codes;            // for verification against q158.py
        case 6: return h->d_codes_t;
        case 7: return h->d_gamma;
        case 8: return h->d_m;
        default: return nullptr;
    }
}

// Uploads fp32 master weights and derives BOTH ternary layouts on the device.
EXPORT_ITT int il_load_f32(void *vp, const float *w_host)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return 1;
    const size_t nw = (size_t)h->N * h->K;
    memcpy(h->h_dw, w_host, nw * sizeof(float));     // h_dw is the largest pinned staging buffer
    if (cudaMemcpy(h->d_w, h->h_dw, nw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return 2;
    if (chn_ter_pack(h->d_w, h->d_gamma, h->d_codes, h->N, h->K)) return 3;
    if (chn_ter_pack_from_codes(h->d_codes, h->d_codes_t, h->N, h->K)) return 3;
    if (cudaMemset(h->d_m, 0, nw * sizeof(float)) != cudaSuccess) return 4;
    if (cudaMemset(h->d_v, 0, nw * sizeof(float)) != cudaSuccess) return 4;
    if (cudaMemset(h->d_mg, 0, (size_t)h->N * sizeof(float)) != cudaSuccess) return 4;
    if (cudaMemset(h->d_vg, 0, (size_t)h->N * sizeof(float)) != cudaSuccess) return 4;
    h->weights_set = true;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 5;
}

// Forward from a device-side float activation matrix (M, K). Result stays in d_out.
EXPORT_ITT int il_fwd_dev(void *vp, const float *d_xf, int M)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    if (!h->weights_set) return 7;
    // quantise straight from the caller's pointer: staging it first cost a 1 MB copy per layer for
    // no benefit, since the kernel reduces and quantises in one pass anyway
    if (cudaMemset(h->d_s_max, 0, sizeof(float)) != cudaSuccess) return 2;
    q_acts_kernel<<<M, 256>>>(d_xf, nullptr, h->d_x, h->d_sx, h->d_s_max, M, h->K);
    if (cudaGetLastError() != cudaSuccess) return 4;
    float s_a = 1.f;
    if (cudaMemcpy(&s_a, h->d_s_max, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 5;
    h->s_a = s_a;
    launch_fwd(h->d_x, h->d_codes, h->d_sx, h->d_gamma, M, h->N, h->K, nullptr, h->d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}

// Backward from a device-side float dOut (M, N). gamma is folded in, per the I4 contract.
EXPORT_ITT int il_bwd_dev(void *vp, const float *d_dyf, int M)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    // no staging copy: this used to move the entire (M, N) dOut matrix - 16 MB on the head - first
    if (cudaMemset(h->d_s_max, 0, sizeof(float)) != cudaSuccess) return 2;
    q_acts_kernel<<<M, 256>>>(d_dyf, h->d_gamma, h->d_dy, h->d_s_o, h->d_s_max, M, h->N);
    if (cudaGetLastError() != cudaSuccess) return 4;
    float s_o = 1.f;
    if (cudaMemcpy(&s_o, h->d_s_max, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 5;
    launch_dx(h->d_dy, h->d_codes_t, h->d_s_o, M, h->N, h->K, nullptr, h->d_dx);
    launch_dw(h->d_dy, h->d_x, s_o, h->s_a, h->N, h->K, M, nullptr, h->d_dw);
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}

// AdamW on the fp32 masters against d_dw, then both code layouts are repacked from the new weights.
// Backward with the ADOPTED split: dgrad integer via dp4a, wgrad on the float pipe (gemm_dw_f32).
// The integer wgrad this project measured 1.44 loss worse flat and 3.11 worse under the reference
// recipe, so the fast loop without this path is the fast-but-worse configuration.
// d_dyf is the UNFOLDED float dOut (M, N); d_act_f the float activation the forward actually used
// (M, K) - not the dequantised int8, which was the drift corrected in task Z.
EXPORT_ITT int il_bwd_dev_f32w(void *vp, const float *d_dyf, const float *d_act_f, int M)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    if (cudaMemset(h->d_s_max, 0, sizeof(float)) != cudaSuccess) return 2;
    q_acts_kernel<<<M, 256>>>(d_dyf, h->d_gamma, h->d_dy, h->d_s_o, h->d_s_max, M, h->N);
    if (cudaGetLastError() != cudaSuccess) return 4;
    float s_o = 1.f;
    if (cudaMemcpy(&s_o, h->d_s_max, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 5;
    (void)s_o;
    launch_dx(h->d_dy, h->d_codes_t, h->d_s_o, M, h->N, h->K, nullptr, h->d_dx);
    launch_dw_f32_v2(d_dyf, d_act_f, h->N, h->K, M, h->d_dw);   // 8x8 tile, bit-identical
    return cudaGetLastError() == cudaSuccess ? 0 : 6;
}

EXPORT_ITT int il_apply(void *vp, float lr, float wd, float b1, float b2, float eps, int step)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return 1;
    const int n = h->N * h->K;
    if (chn_adamw(h->d_dw, h->d_w, h->d_m, h->d_v, n, lr, wd, b1, b2, eps, step)) return 2;
    if (chn_ter_pack(h->d_w, h->d_gamma, h->d_codes, h->N, h->K)) return 3;
    // the transposed layout is derived from the codes, so the two can never disagree
    if (chn_ter_pack_from_codes(h->d_codes, h->d_codes_t, h->N, h->K)) return 3;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 4;
}

// Same step, but the per-channel scale is a LEARNED parameter rather than recomputed as mean|w|.
// The gradient is the projection of dW onto the codes (see dgamma_kernel), so it costs nothing extra.
// Reason to do it: the recomputed mean is biased by the weights themselves, and a sparse ternary
// export was measured to carry a 33% scale error because zeros deflate the mean.
EXPORT_ITT int il_apply_gamma(void *vp, float lr, float wd, float b1, float b2, float eps, int step)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return 1;
    const int n = h->N * h->K;
    if (chn_adamw(h->d_dw, h->d_w, h->d_m, h->d_v, n, lr, wd, b1, b2, eps, step)) return 2;
    if (chn_dgamma(h->d_w, h->d_gamma, h->d_dw, h->d_dgamma, h->N, h->K)) return 3;
    if (chn_adamw(h->d_dgamma, h->d_gamma, h->d_mg, h->d_vg, h->N, lr, 0.f, b1, b2, eps, step))
        return 4;
    if (chn_ter_pack_gamma(h->d_w, h->d_gamma, h->d_codes, h->N, h->K)) return 5;
    if (chn_ter_pack_from_codes(h->d_codes, h->d_codes_t, h->N, h->K)) return 5;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 6;
}

EXPORT_ITT int il_zero_grad(void *vp)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return 1;
    return cudaMemset(h->d_dw, 0, (size_t)h->N * h->K * sizeof(float)) == cudaSuccess ? 0 : 2;
}

EXPORT_ITT void *il_buf(void *vp, int which)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return nullptr;
    switch (which) {
        case 0: return h->h_out;
        case 1: return h->h_dx;
        case 2: return h->h_dw;
        default: return nullptr;
    }
}

EXPORT_ITT int il_backward(void *vp, const signed char *dy, const float *s_dy_host,
                           float s_o, float s_a, int M, float *dx, float *dw)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h || M <= 0 || M > h->maxM) return 1;
    const size_t ny = (size_t)M * h->N, nx = (size_t)M * h->K, nw = (size_t)h->N * h->K;
    memcpy(h->h_dy, dy, ny);
    if (cudaMemcpyAsync(h->d_dy, h->h_dy, ny, cudaMemcpyHostToDevice) != cudaSuccess) return 2;

    // dX = dOut x W; gamma is already folded into dOut by the caller, per the I4 contract
    if (cudaMemcpyAsync(h->d_s_o, s_dy_host, (size_t)M * sizeof(float),
                        cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    launch_dx(h->d_dy, h->d_codes_t, h->d_s_o, M, h->N, h->K, nullptr, h->d_dx);

    // dW = dOut^T x act, both token-major; per-tensor scales only (the reduction runs over tokens)
    launch_dw(h->d_dy, h->d_x, s_o, s_a, h->N, h->K, M, nullptr, h->d_dw);

    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(h->h_dx, h->d_dx, nx * sizeof(float),
                                         cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(h->h_dw, h->d_dw, nw * sizeof(float),
                                         cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return 5;
    if (dx) memcpy(dx, h->h_dx, nx * sizeof(float));
    if (dw) memcpy(dw, h->h_dw, nw * sizeof(float));
    return 0;
}

EXPORT_ITT void il_free(void *vp)
{
    IntLayer *h = (IntLayer *)vp;
    if (!h) return;
    cudaFree(h->d_codes); cudaFree(h->d_codes_t); cudaFree(h->d_gamma);
    cudaFree(h->d_x); cudaFree(h->d_dy); cudaFree(h->d_out); cudaFree(h->d_dx); cudaFree(h->d_dw);
    cudaFree(h->d_sx); cudaFree(h->d_s_o); cudaFree(h->d_dy_f); cudaFree(h->d_s_max);
    cudaFreeHost(h->h_dy_f); cudaFreeHost(h->h_scales);
    cudaFree(h->d_w); cudaFree(h->d_m); cudaFree(h->d_v);
    cudaFree(h->d_dgamma); cudaFree(h->d_mg); cudaFree(h->d_vg);
    cudaFree(h->d_xf);
    cudaFreeHost(h->h_codes); cudaFreeHost(h->h_codes_t); cudaFreeHost(h->h_gamma);
    cudaFreeHost(h->h_x); cudaFreeHost(h->h_dy); cudaFreeHost(h->h_out);
    cudaFreeHost(h->h_dx); cudaFreeHost(h->h_dw);
    delete h;
}
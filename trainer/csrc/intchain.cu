// trainer/csrc/intchain.cu -- the pieces needed to keep a whole training step on the device.
//
// inttrain.cu removed the per-call mallocs and the double copy, but the step still stopped at the
// host: cross-entropy (29.5 ms of softmax), AdamW plus a full ternary re-pack (60.5 ms), and a
// float round trip between every pair of layers. Measured, that left the handle API at 0.48 T-MAC/s
// against 4.13 T-MAC/s in the kernels themselves.
//
// Everything here exists so a step can run without crossing the bus:
//   relu_fwd / relu_bwd      the activation between layers, in place on a device buffer
//   ter_pack_kernel          fp32 master weights -> per-row gamma + 2-bit codes, on device
//   adamw_kernel             AdamW over master weights, on device
//   ce_kernel                softmax + NLL loss and dLogits, on device
//
// The ternary rule is the verified one from trainer/q158.py: gamma = mean|w| per row (floored),
// code = clip(round(w / gamma), -1, 1), packed four to a byte, LSB first.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

__global__ void relu_fwd_kernel(float *x, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        x[i] = x[i] > 0.f ? x[i] : 0.f;
}

// The mask is taken from the pre-activation buffer, which the caller keeps from the forward pass.
__global__ void relu_bwd_kernel(float *d, const float *z, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        if (z[i] <= 0.f) d[i] = 0.f;
}

// One block per output row: gamma is a per-row quantity, so the reduction must not cross rows.
__global__ void ter_pack_kernel(const float *__restrict__ w, float *__restrict__ gamma,
                                unsigned char *__restrict__ codes, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const float *wr = w + (size_t)row * K;
    float sum = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) sum += fabsf(wr[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float warp_sum[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) total += warp_sum[i];
        const float g = total / (float)K;
        // floor matches TERNARY_SCALE_EPS in trainer/q158.py: an all-zero row must not divide by zero
        gamma[row] = g > 1e-12f ? g : 1e-12f;
        // hand the scale back through shared memory: reading the block's own global write back
        // gave wrong codes for K=512 (bytes from thread 8 onward), while the transposed kernel,
        // which staged through shared, was correct at every size
        warp_sum[0] = 1.f / gamma[row];
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int base = threadIdx.x * 4; base < K; base += blockDim.x * 4) {
        unsigned int byte = 0;
        for (int j = 0; j < 4; j++) {
            const int i = base + j;
            int code = 1;                       // 1 decodes to 0, and is the padding code past K
            if (i < K) {
                const float v = wr[i] * inv;
                const int r = (int)rintf(v);
                const int t = r > 1 ? 1 : (r < -1 ? -1 : r);
                code = t + 1;                   // -1 -> 0, 0 -> 1, +1 -> 2
            }
            byte |= (unsigned int)code << (2 * j);
        }
        codes[(size_t)row * ((K + 3) / 4) + (base >> 2)] = (unsigned char)byte;
    }
}

// Building the transposed layout by re-reading w reads one float per 2 KB stride, which is why it
// measured 0.552 ms against 0.171 ms for the row-major pack. Every code is already in the packed
// row-major array, so gather from there instead: 1 MB of input rather than 16 MB, and the codes are
// identical by construction rather than by re-deriving the quantisation.
__global__ void ter_from_codes_t_kernel(const unsigned char *__restrict__ codes,
                                        unsigned char *__restrict__ codes_t, int N, int K)
{
    const int kb = K / 4;                        // bytes per row of the row-major layout
    const int nb = N / 4;                        // bytes per row of the transposed layout
    const int total = K * nb;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        const int k = idx / nb;                  // column of w
        const int j = idx - k * nb;              // group of four rows
        unsigned int byte = 0;
        for (int t = 0; t < 4; t++) {
            const int row = 4 * j + t;
            // code for (row, k) sits in byte k/4 of that row, lanes (k%4)
            const unsigned int src = codes[(size_t)row * kb + (k >> 2)];
            byte |= ((src >> (2 * (k & 3))) & 3u) << (2 * t);
        }
        codes_t[idx] = (unsigned char)byte;
    }
}

// Learned per-channel scale: dgamma[n] = sum_k dW[n,k] * code[n,k]. Because the forward is
// y_n = gamma_n * sum_k code_nk x_k, the gradient with respect to gamma_n is the projection of dW
// onto the codes themselves, so no extra GEMM is needed - dW already exists.
__global__ void dgamma_kernel(const float *__restrict__ w, const float *__restrict__ gamma,
                              const float *__restrict__ dw, float *__restrict__ dgamma,
                              int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const float inv = 1.f / gamma[row];
    float sum = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const int t = (int)rintf(w[(size_t)row * K + i] * inv);
        const int code = t > 1 ? 1 : (t < -1 ? -1 : t);
        sum += dw[(size_t)row * K + i] * (float)code;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float warp_sum[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) total += warp_sum[i];
        warp_sum[0] = total;
        dgamma[row] = total;
    }
}

// Packs codes using a SUPPLIED gamma, so a learned scale is not overwritten by a fresh mean|w|.
__global__ void ter_pack_gamma_kernel(const float *__restrict__ w, const float *__restrict__ gamma,
                                      unsigned char *__restrict__ codes, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const float inv = 1.f / gamma[row];
    for (int base = threadIdx.x * 4; base < K; base += blockDim.x * 4) {
        unsigned int byte = 0;
        for (int j = 0; j < 4; j++) {
            const int i = base + j;
            int code = 1;
            if (i < K) {
                const int t = (int)rintf(w[(size_t)row * K + i] * inv);
                code = (t > 1 ? 1 : (t < -1 ? -1 : t)) + 1;
            }
            byte |= (unsigned int)code << (2 * j);
        }
        codes[(size_t)row * ((K + 3) / 4) + (base >> 2)] = (unsigned char)byte;
    }
}

// The dX path needs the SAME ternary matrix packed transposed (trainer/q158.py:pack_ternary_dx).
// Row r of that layout is column r of w, so the row length is the column count.
// The dX path needs the SAME ternary matrix packed transposed (trainer/q158.py:pack_ternary_dx).
// The scale for entry (i, j) is gamma[i] - the ORIGINAL row of w - not a mean over the transposed
// row. Computing a fresh row mean here would quantise to different signs than the forward codes,
// which is exactly the drift the q158 module exists to prevent.
__global__ void ter_pack_t_kernel(const float *__restrict__ w, const float *__restrict__ gamma,
                                  unsigned char *__restrict__ codes, int K, int N)
{
    const int col = blockIdx.x;
    if (col >= K) return;
    for (int base = threadIdx.x * 4; base < N; base += blockDim.x * 4) {
        unsigned int byte = 0;
        for (int j = 0; j < 4; j++) {
            const int i = base + j;
            int code = 1;                       // padding decodes to 0
            if (i < N) {
                const int t = (int)rintf(w[(size_t)i * K + col] / gamma[i]);
                code = (t > 1 ? 1 : (t < -1 ? -1 : t)) + 1;
            }
            byte |= (unsigned int)code << (2 * j);
        }
        codes[(size_t)col * ((N + 3) / 4) + (base >> 2)] = (unsigned char)byte;
    }
}

__global__ void adamw_kernel(float *__restrict__ w, float *__restrict__ m, float *__restrict__ v,
                             const float *__restrict__ g, int n, float lr, float wd,
                             float b1, float b2, float eps, float bc1, float bc2)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const float gi = g[i];
        m[i] = b1 * m[i] + (1.f - b1) * gi;
        v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
        const float mhat = m[i] / bc1, vhat = v[i] / bc2;
        w[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * w[i]);
    }
}

// Softmax + negative log likelihood over the vocabulary, one block per token. With dlogits != null
// it also writes (softmax - onehot) in place, which is exactly the gradient at the logits.
__global__ void ce_kernel(const float *__restrict__ logits, const int *__restrict__ targets,
                          int M, int V, float *__restrict__ loss, float *__restrict__ dlogits)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const float *lr = logits + (size_t)row * V;

    float mx = -INFINITY;
    for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmaxf(mx, lr[i]);
    __shared__ float warp_red[32];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warp_red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) m = fmaxf(m, warp_red[i]);
        warp_red[0] = m;
    }
    __syncthreads();
    const float shift = warp_red[0];

    float sum = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) sum += expf(lr[i] - shift);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __syncthreads();
    if (lane == 0) warp_red[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) s += warp_red[i];
        warp_red[0] = s;
        const int tgt = targets[row];
        // loss is accumulated on the device: only this scalar crosses back to the host
        atomicAdd(loss, (logf(s) + shift) - lr[tgt]);
    }
    __syncthreads();
    if (dlogits) {
        float *dr = dlogits + (size_t)row * V;
        const float inv = 1.f / warp_red[0];
        const int tgt = targets[row];
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float p = expf(lr[i] - shift) * inv;
            if (i == tgt) p -= 1.f;
            dr[i] = p;
        }
    }
}

#if defined(_WIN32)
#define EXPORT_CHN extern "C" __declspec(dllexport)
#else
#define EXPORT_CHN extern "C" __attribute__((visibility("default")))
#endif

EXPORT_CHN void chn_relu_fwd(float *d_x, int n)
{
    relu_fwd_kernel<<<(n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024, 256>>>(d_x, n);
}

EXPORT_CHN void chn_relu_bwd(float *d_dx, const float *d_z, int n)
{
    relu_bwd_kernel<<<(n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024, 256>>>(d_dx, d_z, n);
}

EXPORT_CHN int chn_ter_pack(const float *d_w, float *d_gamma, unsigned char *d_codes, int N, int K)
{
    ter_pack_kernel<<<N, 256>>>(d_w, d_gamma, d_codes, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// Transposed layout straight from the row-major codes: same codes, a tenth of the traffic.
EXPORT_CHN int chn_ter_pack_from_codes(const unsigned char *d_codes, unsigned char *d_codes_t,
                                       int N, int K)
{
    const int nb = N / 4;
    const int total = K * nb;
    ter_from_codes_t_kernel<<<(total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096, 256>>>(
        d_codes, d_codes_t, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_ter_pack_t(const float *d_w, float *d_gamma, unsigned char *d_codes, int K,
                              int N)
{
    // gamma comes from chn_ter_pack: the transposed layout must not invent its own scale
    ter_pack_t_kernel<<<K, 256>>>(d_w, d_gamma, d_codes, K, N);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_dgamma(const float *d_w, const float *d_gamma, const float *d_dw,
                          float *d_dgamma, int N, int K)
{
    dgamma_kernel<<<N, 256>>>(d_w, d_gamma, d_dw, d_dgamma, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_ter_pack_gamma(const float *d_w, const float *d_gamma,
                                  unsigned char *d_codes, int N, int K)
{
    ter_pack_gamma_kernel<<<N, 256>>>(d_w, d_gamma, d_codes, N, K);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_adamw(const float *d_g, float *d_w, float *d_m, float *d_v, int n,
                         float lr, float wd, float b1, float b2, float eps, int step)
{
    // bias correction in closed form so the kernel does not need a loop counter
    const float bc1 = 1.f - powf(b1, (float)step);
    const float bc2 = 1.f - powf(b2, (float)step);
    adamw_kernel<<<(n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096, 256>>>(
        d_w, d_m, d_v, d_g, n, lr, wd, b1, b2, eps, bc1, bc2);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_ce(const float *d_logits, const int *d_targets, int M, int V,
                      float *d_loss, float *d_dlogits)
{
    ce_kernel<<<M, 256>>>(d_logits, d_targets, M, V, d_loss, d_dlogits);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// A block of pinned host memory the caller may read directly, and a device scratch allocator, so
// the caller never has to hold raw addresses across ctypes boundaries by hand.
// Both wgrad tunings, so the 8x8 tile can be measured against the 4x4 one that shipped first.
EXPORT_CHN int chn_dw_f32(const float *d_do, const float *d_act, int M, int N, int T, float *d_out)
{
    launch_dw_f32(d_do, d_act, M, N, T, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_dw_f32_v2(const float *d_do, const float *d_act, int M, int N, int T,
                             float *d_out)
{
    launch_dw_f32_v2(d_do, d_act, M, N, T, d_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

EXPORT_CHN void *chn_scratch(size_t bytes)
{
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

EXPORT_CHN void chn_free(void *p) { if (p) cudaFree(p); }

EXPORT_CHN int chn_copy_h2d(void *d, const void *h, size_t bytes)
{
    return cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_copy_d2h(void *h, const void *d, size_t bytes)
{
    return cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_copy_d2d(void *dst, const void *src, size_t bytes)
{
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess ? 0 : 1;
}

EXPORT_CHN int chn_zero(void *d, size_t bytes)
{
    return cudaMemset(d, 0, bytes) == cudaSuccess ? 0 : 1;
}
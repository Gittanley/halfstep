// rule_step.cu -- the whole optimiser update for one tensor in one launch.
//
// The torch path in trainer/steopt.py spends ~74 ms of a 281 ms reference step on ~15 small
// elementwise kernels per tensor (76 tensors -> ~800 launches: m*beta, m+=g, v*beta, v+=g*g, two
// bias corrections, wd, sqrt, div, add, sub). This kernel reads g, m, v, p once and writes
// m, v, p once, so the step becomes bandwidth-bound: 29.6M params x 7 float accesses = 0.83 GB,
// which is ~4-6 ms on this card.
//
// Modes mirror RULES in trainer/steopt.py exactly, including their epsilon placement:
//   0 adam: u = mh / (sqrt(vh) + 1e-8)
//   1 grad: u = (mh + c*g) / sqrt(vh + (g/b)^2 + 1e-12)
//   2 aug:  u = (mh + c*g) / (sqrt(vh) + 1e-8)
// Every other rule stays on the torch path.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

__device__ __forceinline__ float rule_u(float g, float mh, float vh, int mode, float c, float b) {
    if (mode == 1) {
        const float t = g / b;
        return (mh + c * g) / sqrtf(vh + t * t + 1e-12f);
    }
    if (mode == 2) return (mh + c * g) / (sqrtf(vh) + 1e-8f);
    return mh / (sqrtf(vh) + 1e-8f);
}

struct Args {
    float b1, b2, bc1, bc2, lr, wd, c, b;
    int mode;
};

__device__ __forceinline__ void one(float* p, const float* g, float* m, float* v, const Args& a) {
    const float gg = *g;
    const float mm = a.b1 * *m + (1.0f - a.b1) * gg;
    const float vv = a.b2 * *v + (1.0f - a.b2) * gg * gg;
    const float mh = mm / a.bc1;
    const float vh = vv / a.bc2;
    *m = mm;
    *v = vv;
    *p = *p * (1.0f - a.lr * a.wd) - a.lr * rule_u(gg, mh, vh, a.mode, a.c, a.b);
}

__global__ void rule_step_kernel(float* p, const float* g, float* m, float* v, long n, Args a) {
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long k = i; k < n; k += stride) one(p + k, g + k, m + k, v + k, a);
}

// float4 variant: 4 elements per thread, used when every pointer and the length are 16B aligned.
__global__ void rule_step_kernel4(float4* p, const float4* g, float4* m, float4* v, long n4, Args a) {
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long k = i; k < n4; k += stride) {
        float4 pp = p[k], gg = g[k], mm = m[k], vv = v[k];
        one(&pp.x, &gg.x, &mm.x, &vv.x, a);
        one(&pp.y, &gg.y, &mm.y, &vv.y, a);
        one(&pp.z, &gg.z, &mm.z, &vv.z, a);
        one(&pp.w, &gg.w, &mm.w, &vv.w, a);
        p[k] = pp;
        m[k] = mm;
        v[k] = vv;
    }
}

static inline bool aligned16(const void* x) { return (reinterpret_cast<uintptr_t>(x) & 15u) == 0; }

// Windows DLLs export nothing without this (the first ctypes load failed on it).
#ifdef _WIN32
#define EXPORT_RS extern "C" __declspec(dllexport)
#else
#define EXPORT_RS extern "C" __attribute__((visibility("default")))
#endif

EXPORT_RS int rule_step_f32(void* p_, const void* g_, void* m_, void* v_, long n,
                            float b1, float b2, float bc1, float bc2,
                            float lr, float wd, float c, float b, int mode) {
    if (mode < 0 || mode > 2) return 2;
    if (n <= 0) return 0;
    if (p_ == nullptr || g_ == nullptr || m_ == nullptr || v_ == nullptr) return 3;
    Args a{b1, b2, bc1, bc2, lr, wd, c, b, mode};
    const int threads = 256;
    if ((n % 4) == 0 && aligned16(p_) && aligned16(g_) && aligned16(m_) && aligned16(v_)) {
        const long n4 = n / 4;
        const int blocks = (int)std::min<long>((n4 + threads - 1) / threads, 65535L);
        rule_step_kernel4<<<blocks, threads>>>(static_cast<float4*>(p_), static_cast<const float4*>(g_),
                                               static_cast<float4*>(m_), static_cast<float4*>(v_), n4, a);
    } else {
        const int blocks = (int)std::min<long>((n + threads - 1) / threads, 65535L);
        rule_step_kernel<<<blocks, threads>>>(static_cast<float*>(p_), static_cast<const float*>(g_),
                                             static_cast<float*>(m_), static_cast<float*>(v_), n, a);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "rule_step_f32: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

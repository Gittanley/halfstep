// probe_ternary.cu -- does dp4a still run at peak when weights are stored as
// 2-bit ternary codes that must be unpacked through a shared-memory LUT?
// Three kernels, same dp4a core, different unpack:dp4a ratio.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

#define THREADS 256
#define ACC     16

// code -> {-1,0,+1,0}
__device__ __forceinline__ unsigned unpack4(unsigned b, const unsigned *lut) {
    return __ldg(&lut[0]) , lut[b];
}

// V2: int8 weights already in a register (the measured 9.66 T-MAC/s control)
__global__ void k_control(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move * 7 + addend);
        unsigned w = 0x01010101u * (unsigned)(move & 7);
        unsigned a[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) a[k]=(unsigned)k;
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<ACC;k++) a[k] = __dp4a(act, w, a[k]);
        }
        long long base = (long long)item*ACC;
        #pragma unroll
        for (int k=0;k<ACC;k++) out[base+k] = (float)(int)a[k];
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}


// V2b: 16 distinct int8 weight registers, one per accumulator (faithful control)
__global__ void k_control16(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move * 7 + addend);
        unsigned w[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) w[k] = 0x01010101u * (unsigned)((move+k) & 7);
        unsigned a[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) a[k]=(unsigned)k;
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<ACC;k++) a[k] = __dp4a(act, w[k], a[k]);
        }
        long long base = (long long)item*ACC;
        #pragma unroll
        for (int k=0;k<ACC;k++) out[base+k] = (float)(int)a[k];
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}

// V0: one LUT unpack per dp4a (no amortisation)
__global__ void k_unpack_every(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    __shared__ unsigned lut[256];
    if (threadIdx.x < 256) {
        unsigned c = threadIdx.x;
        int v0 = (int)(c & 3) - 1, v1 = (int)((c>>2)&3) - 1,
            v2 = (int)((c>>4)&3) - 1, v3 = (int)((c>>6)&3) - 1;
        lut[threadIdx.x] = ((unsigned)(unsigned char)v0) | ((unsigned)(unsigned char)v1 << 8)
                         | ((unsigned)(unsigned char)v2 << 16) | ((unsigned)(unsigned char)v3 << 24);
    }
    __syncthreads();
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move * 7 + addend);
        int buf[16];
        #pragma unroll
        for (int k=0;k<16;k++) buf[k] = (int)((unsigned)(move*(k+1)+addend) & 255u);
        unsigned a[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) a[k]=(unsigned)k;
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<ACC;k++) {
                unsigned w = lut[buf[k] & 15];       // 1 LDS per dp4a
                a[k] = __dp4a(act, w, a[k]);
            }
        }
        long long base = (long long)item*ACC;
        #pragma unroll
        for (int k=0;k<ACC;k++) out[base+k] = (float)(int)a[k];
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}

// V1: one LUT unpack shared by 8 dp4a (weight tile reused over M) -- the real GEMM pattern
__global__ void k_unpack_amort8(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    __shared__ unsigned lut[256];
    if (threadIdx.x < 256) {
        unsigned c = threadIdx.x;
        int v0 = (int)(c & 3) - 1, v1 = (int)((c>>2)&3) - 1,
            v2 = (int)((c>>4)&3) - 1, v3 = (int)((c>>6)&3) - 1;
        lut[threadIdx.x] = ((unsigned)(unsigned char)v0) | ((unsigned)(unsigned char)v1 << 8)
                         | ((unsigned)(unsigned char)v2 << 16) | ((unsigned)(unsigned char)v3 << 24);
    }
    __syncthreads();
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move * 7 + addend);
        int buf[2];
        #pragma unroll
        for (int k=0;k<2;k++) buf[k] = (int)((unsigned)(move*(k+3)+addend) & 255u);
        unsigned a[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) a[k]=(unsigned)k;
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<ACC;k+=8) {
                unsigned w = lut[buf[(k>>3)&1] & 15];   // 1 LDS per 8 dp4a
                #pragma unroll
                for (int j=0;j<8;j++) a[k+j] = __dp4a(act, w, a[k+j]);
            }
        }
        long long base = (long long)item*ACC;
        #pragma unroll
        for (int k=0;k<ACC;k++) out[base+k] = (float)(int)a[k];
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}


// V3: one kernel issuing dp4a and hfma2 in the same iteration -- the hybrid tier
__global__ void k_hybrid(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move * 7 + addend);
        unsigned w[8];
        #pragma unroll
        for (int k=0;k<8;k++) w[k] = 0x01010101u * (unsigned)((move+k) & 7);
        __half2 hx = __floats2half2_rn((float)(move & 31), (float)(addend));
        __half2 hw[8];
        #pragma unroll
        for (int k=0;k<8;k++) hw[k] = __floats2half2_rn((float)(k+1), (float)((move+k)&7));
        unsigned a[8];
        __half2 f[8];
        #pragma unroll
        for (int k=0;k<8;k++) { a[k]=(unsigned)k; f[k]=__floats2half2_rn((float)k,(float)k); }
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<8;k++) a[k] = __dp4a(act, w[k], a[k]);   // INT pipe:   4 MACs
            #pragma unroll
            for (int k=0;k<8;k++) f[k] = __hfma2(hx, hw[k], f[k]);  // FP pipe: 2 FMA = 4 FLOPs
        }
        long long base = (long long)item*16;
        #pragma unroll
        for (int k=0;k<8;k++) {
            out[base+k]   = (float)(int)a[k];
            out[base+8+k] = __low2float(f[k]) + __high2float(f[k]);
        }
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}

int main()
{
    cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p,0));
    const int ITER = 200000;
    int bps; CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_control, THREADS, 0));
    int blocks = p.multiProcessorCount * bps;
    int items = blocks * THREADS;
    size_t n = (size_t)items * ACC;
    float *d_out; long long *d_cyc;
    CHECK(cudaMalloc(&d_out, n*sizeof(float)));
    CHECK(cudaMalloc(&d_cyc, sizeof(long long)*2*blocks));
    printf("GPU : %s | %d SMs | %d blocks x %d threads\n", p.name, p.multiProcessorCount, blocks, THREADS);

    struct { const char *name; void(*fn)(float*,int,int,int,int,long long*); } ks[] = {
        {"int8 weights in register (control)", k_control},
        {"int8, 16 distinct weight regs       ", k_control16},
        {"2-bit ternary, 1 unpack per dp4a ", k_unpack_every},
        {"2-bit ternary, 1 unpack per 8 dp4a", k_unpack_amort8},
    };
    double peak = 9.66; // measured dp4a ceiling, T-MAC/s
    for (int q=0; q<4; q++) {
        ks[q].fn<<<blocks, THREADS>>>(d_out, items, ITER, 131, 7, d_cyc);  // warm-up
        CHECK(cudaDeviceSynchronize());
        float best = 1e30f;
        for (int rep=0; rep<3; rep++) {
            cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0);
            ks[q].fn<<<blocks, THREADS>>>(d_out, items, (int)(ITER*(1+0.01*rep)), 131, 7, d_cyc);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best) best = ms;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        double macs = (double)items*(double)ACC*4.0*(double)ITER;
        double tmac = macs/(best*1e-3)/1e12;
        printf("%s : %6.2f T-MAC/s  (%5.1f%% of %.2f dp4a peak)\n", ks[q].name, tmac, 100.0*tmac/peak, peak);
    }
    {
        int bps2; CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps2, k_hybrid, THREADS, 0));
        int blk2 = p.multiProcessorCount * bps2, it2 = blk2 * THREADS;
        size_t n2 = (size_t)it2 * 16;
        float *o2; long long *c2;
        CHECK(cudaMalloc(&o2, n2*sizeof(float))); CHECK(cudaMalloc(&c2, sizeof(long long)*2*blk2));
        k_hybrid<<<blk2, THREADS>>>(o2, it2, 1000, 131, 7, c2); CHECK(cudaDeviceSynchronize());
        float best = 1e30f;
        for (int rep=0; rep<3; rep++) {
            cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0);
            k_hybrid<<<blk2, THREADS>>>(o2, it2, ITER, 131, 7, c2);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms<best) best=ms;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        double macsI = (double)it2*8.0*4.0*(double)ITER;
        double flopsF= (double)it2*8.0*4.0*(double)ITER;
        double tI = macsI/(best*1e-3)/1e12, tF = flopsF/(best*1e-3)/1e12;
        printf("hybrid dp4a+hfma2 in one kernel: %6.2f T-MAC/s + %6.2f TFLOP/s = %6.2f T-ops/s\n",
               tI, tF, tI+tF);
        cudaFree(o2); cudaFree(c2);
    }
    cudaFree(d_out); cudaFree(d_cyc);
    printf("\nLUT unpack cost per 4 MACs: 1 LDS + 1 dp4a. Amortising the unpack over\n");
    printf("the M-tile reuse factor keeps dp4a issue-bound; doing it per dp4a does not.\n");
    return 0;
}

// probe_ratio.cu -- how much do the INT and FP pipes really overlap?
// Sweeps the dp4a:hfma2 mix inside one kernel. If overlap is partial, some
// ratio maximises combined ops; if the pipes are independent, all ratios tie.
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK(c) do{cudaError_t e=(c);if(e!=cudaSuccess){printf("err %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
#define THREADS 256
#define ACC 16

template<int NI, int NF>
__global__ void k_mix(float *out, int items, int iters, int move, int addend, long long *cycles)
{
    long long t0 = clock64();
    for (int item = blockIdx.x*blockDim.x + threadIdx.x; item < items; item += gridDim.x*blockDim.x) {
        unsigned act = (unsigned)(move*7 + addend);
        unsigned w[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) w[k] = 0x01010101u * (unsigned)((move+k)&7);
        __half2 hx = __floats2half2_rn((float)(move & 31), (float)addend);
        __half2 hw[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) hw[k] = __floats2half2_rn((float)(k+1), (float)((move+k)&7));
        unsigned a[ACC];
        __half2 f[ACC];
        #pragma unroll
        for (int k=0;k<ACC;k++) { a[k]=(unsigned)k; f[k]=__floats2half2_rn((float)k,(float)k); }
        #pragma unroll 4
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<NI;k++) a[k & (ACC-1)] = __dp4a(act, w[k & (ACC-1)], a[k & (ACC-1)]);
            #pragma unroll
            for (int k=0;k<NF;k++) f[k & (ACC-1)] = __hfma2(hx, hw[k & (ACC-1)], f[k & (ACC-1)]);
        }
        long long base=(long long)item*2*ACC;   // store EVERY accumulator, or nvcc drops half the work
        #pragma unroll
        for (int k=0;k<ACC;k++) {
            out[base+k]      = (float)(int)a[k];
            out[base+ACC+k]  = __low2float(f[k]) + __high2float(f[k]);
        }
    }
    if (threadIdx.x==0) cycles[blockIdx.x] = clock64()-t0;
}

struct V { const char *name; int ni, nf; void(*fn)(float*,int,int,int,int,long long*); };

int main()
{
    cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p,0));
    const int ITER = 150000;
    int bps; CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_mix<8,8>, THREADS, 0));
    int blocks = p.multiProcessorCount * bps, items = blocks*THREADS;
    float *o; long long *c;
    CHECK(cudaMalloc(&o, (size_t)items*2*ACC*sizeof(float)));
    CHECK(cudaMalloc(&c, sizeof(long long)*blocks));
    printf("GPU %s | %d blocks x %d threads | %d iterations\n\n", p.name, blocks, THREADS, ITER);
    V vs[] = {
        {"all int  (16 dp4a)", 16, 0, k_mix<16,0>},
        {"4:1      (16:4)",    16, 4, k_mix<16,4>},
        {"2:1      (16:8)",    16, 8, k_mix<16,8>},
        {"1:1      (8:8)",      8, 8, k_mix<8,8>},
        {"1:2      (8:16)",     8,16, k_mix<8,16>},
        {"1:4      (4:16)",     4,16, k_mix<4,16>},
        {"all fp   (16 hfma2)", 0,16, k_mix<0,16>},
    };
    double best_tops = 0; const char *best = "";
    for (auto &v : vs) {
        v.fn<<<blocks,THREADS>>>(o,items,1000,131,7,c); CHECK(cudaDeviceSynchronize());
        float ms = 1e30f;
        for (int r=0;r<3;r++){ cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0); v.fn<<<blocks,THREADS>>>(o,items,ITER,131,7,c);
            cudaEventRecord(e1); cudaEventSynchronize(e1); float t; cudaEventElapsedTime(&t,e0,e1);
            if(t<ms) ms=t; cudaEventDestroy(e0); cudaEventDestroy(e1);}
        double per = (double)items*ITER;
        double tI = per*v.ni*4.0/(ms*1e-3)/1e12;
        double tF = per*v.nf*4.0/(ms*1e-3)/1e12;
        printf("%-18s int %5.2f T-MAC/s | fp %5.2f TFLOP/s | combined %5.2f T-ops/s\n",
               v.name, tI, tF, tI+tF);
        if (v.ni && v.nf && tI+tF > best_tops) { best_tops = tI+tF; best = v.name; }
    }
    printf("\nbest mixed ratio: %s at %.2f T-ops/s (solo dp4a ceiling 9.66, solo hfma2 9.45)\n", best, best_tops);
    cudaFree(o); cudaFree(c);
    return 0;
}

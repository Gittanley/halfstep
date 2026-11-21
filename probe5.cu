#include <cstdio>
#include <cuda_runtime.h>
#define A 8
// non-affine recurrence: a*m + (a>>16) cannot be closed-formed
#define STEP(a) ((a)*1664525u + ((a)>>16))

__global__ void k_imad(float *out, int items, int iters) {
    for (int item=blockIdx.x*blockDim.x+threadIdx.x; item<items; item+=gridDim.x*blockDim.x) {
        unsigned a[A];
        #pragma unroll
        for (int k=0;k<A;k++) a[k]=(unsigned)item+k+1;
        #pragma unroll 16
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<A;k++) a[k]=STEP(a[k]);
        }
        unsigned s=0;
        #pragma unroll
        for (int k=0;k<A;k++) s+=a[k];
        out[item]=(float)s;
    }
}
__global__ void k_dp4a(float *out, int items, int iters) {
    for (int item=blockIdx.x*blockDim.x+threadIdx.x; item<items; item+=gridDim.x*blockDim.x) {
        int x=0x01010101, y=0x02020202, a[A];
        #pragma unroll
        for (int k=0;k<A;k++) a[k]=k;
        #pragma unroll 16
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<A;k++) a[k]=__dp4a(x,y,a[k]);
        }
        int s=0;
        #pragma unroll
        for (int k=0;k<A;k++) s+=a[k];
        out[item]=(float)s;
    }
}
__global__ void k_mix(float *hout, float *iout, int items, int iters) {
    for (int item=blockIdx.x*blockDim.x+threadIdx.x; item<items; item+=gridDim.x*blockDim.x) {
        unsigned a[A]; int b[A];
        int x=0x01010101, y=0x02020202;
        #pragma unroll
        for (int k=0;k<A;k++) { a[k]=(unsigned)item+k+1; b[k]=k; }
        #pragma unroll 16
        for (int i=0;i<iters;i++) {
            #pragma unroll
            for (int k=0;k<A;k++) { a[k]=STEP(a[k]); b[k]=__dp4a(x,y,b[k]); }
        }
        long long base=(long long)item*A;
        #pragma unroll
        for (int k=0;k<A;k++) { hout[base+k]=(float)a[k]; iout[base+k]=(float)b[k]; }
    }
}
static float tm(void(*k)(float*,int,int), float*d, int items, int it){
    cudaEvent_t s,e; cudaEventCreate(&s);cudaEventCreate(&e);
    k<<<40,512>>>(d,items,it); cudaDeviceSynchronize(); float best=1e30f;
    for(int r=0;r<5;r++){cudaEventRecord(s);k<<<40,512>>>(d,items,it);cudaEventRecord(e);
        cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,s,e);if(ms<best)best=ms;}
    return best;
}
int main(){
    int items=40*512; float *d,*d2; cudaMalloc(&d,(size_t)items*A*sizeof(float)); cudaMalloc(&d2,(size_t)items*A*sizeof(float));
    // scaling check: 4x iterations must cost ~4x time
    for (int it : {100000, 400000}) {
        float m1=tm(k_imad,d,items,it), m2=tm(k_dp4a,d,items,it);
        printf("iters=%6d  imad %6.2f ms (%.2f T-inst/s)   dp4a %6.2f ms (%.2f T-MAC/s)\n",
            it, m1, (double)items*A*it*2.0/(m1/1000.0)/1e12, m2, (double)items*A*it*4.0/(m2/1000.0)/1e12);
    }
    // mixed, timed by hand
    int it=400000;
    cudaEvent_t s,e; cudaEventCreate(&s);cudaEventCreate(&e);
    k_mix<<<40,512>>>(d,d2,items,it); cudaDeviceSynchronize();
    float best=1e30f;
    for(int r=0;r<5;r++){cudaEventRecord(s);k_mix<<<40,512>>>(d,d2,items,it);cudaEventRecord(e);
        cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,s,e);if(ms<best)best=ms;}
    double imad=(double)items*A*it/(best/1000.0)/1e12, dp=(double)items*A*it*4.0/(best/1000.0)/1e12;
    printf("mixed %6.2f ms -> imad %.2f T-MAC/s + dp4a %.2f T-MAC/s\n", best, imad, dp);
    return 0;
}

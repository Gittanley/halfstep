#include <cstdio>
#include <cuda_runtime.h>
#define A 8
// constant LCG (what a beginner writes)
#define LCG(a) ((a)*1664525u + 1013904223u)
// coupled: 1 IMAD per MAC, and no closed form because the addend is another accumulator
#define COUP(a,k) ((a)[k]*1664525u + (a)[((k)+1)&(A-1)])

__global__ void k_lcg(float *out,int items,int iters){
    for(int item=blockIdx.x*blockDim.x+threadIdx.x;item<items;item+=gridDim.x*blockDim.x){
        unsigned a[A];
        #pragma unroll
        for(int k=0;k<A;k++) a[k]=(unsigned)item+k+1;
        #pragma unroll 16
        for(int i=0;i<iters;i++){
            #pragma unroll
            for(int k=0;k<A;k++) a[k]=LCG(a[k]);
        }
        unsigned s=0;
        #pragma unroll
        for(int k=0;k<A;k++) s+=a[k];
        out[item]=(float)s;
    }
}
__global__ void k_coup(float *out,int items,int iters){
    for(int item=blockIdx.x*blockDim.x+threadIdx.x;item<items;item+=gridDim.x*blockDim.x){
        unsigned a[A];
        #pragma unroll
        for(int k=0;k<A;k++) a[k]=(unsigned)item+k+1;
        #pragma unroll 16
        for(int i=0;i<iters;i++){
            unsigned n[A];
            #pragma unroll
            for(int k=0;k<A;k++) n[k]=COUP(a,k);
            #pragma unroll
            for(int k=0;k<A;k++) a[k]=n[k];
        }
        unsigned s=0;
        #pragma unroll
        for(int k=0;k<A;k++) s+=a[k];
        out[item]=(float)s;
    }
}
__global__ void k_mixc(float *hout,float *iout,int items,int iters){
    for(int item=blockIdx.x*blockDim.x+threadIdx.x;item<items;item+=gridDim.x*blockDim.x){
        unsigned a[A]; int b[A]; int x=0x01010101,y=0x02020202;
        #pragma unroll
        for(int k=0;k<A;k++){a[k]=(unsigned)item+k+1;b[k]=k;}
        #pragma unroll 16
        for(int i=0;i<iters;i++){
            unsigned n[A];
            #pragma unroll
            for(int k=0;k<A;k++) n[k]=COUP(a,k);
            #pragma unroll
            for(int k=0;k<A;k++) a[k]=n[k];
            #pragma unroll
            for(int k=0;k<A;k++) b[k]=__dp4a(x,y,b[k]);
        }
        long long base=(long long)item*A;
        #pragma unroll
        for(int k=0;k<A;k++){hout[base+k]=(float)a[k];iout[base+k]=(float)b[k];}
    }
}
static float tm(void(*k)(float*,int,int),float*d,int items,int it){
    cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);
    k<<<40,512>>>(d,items,it);cudaDeviceSynchronize();float best=1e30f;
    for(int r=0;r<5;r++){cudaEventRecord(s);k<<<40,512>>>(d,items,it);cudaEventRecord(e);
        cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,s,e);if(ms<best)best=ms;}
    return best;
}
int main(){
    int items=40*512; float *d,*d2;
    cudaMalloc(&d,(size_t)items*A*sizeof(float)); cudaMalloc(&d2,(size_t)items*A*sizeof(float));
    printf("scaling check, constant LCG (should scale with iters):\n");
    for(int it:{50000,200000}){
        float m=tm(k_lcg,d,items,it);
        printf("  iters=%6d  %6.2f ms -> %.2f T-MAC/s\n",it,m,(double)items*A*it/(m/1000.0)/1e12);
    }
    printf("coupled IMAD (1 instr per MAC):\n");
    for(int it:{100000,400000}){
        float m=tm(k_coup,d,items,it);
        printf("  iters=%6d  %6.2f ms -> %.2f T-MAC/s\n",it,m,(double)items*A*it/(m/1000.0)/1e12);
    }
    // mixed
    int it=400000;
    cudaEvent_t s,e;cudaEventCreate(&s);cudaEventCreate(&e);
    k_mixc<<<40,512>>>(d,d2,items,it);cudaDeviceSynchronize();float best=1e30f;
    for(int r=0;r<5;r++){cudaEventRecord(s);k_mixc<<<40,512>>>(d,d2,items,it);cudaEventRecord(e);
        cudaEventSynchronize(e);float ms;cudaEventElapsedTime(&ms,s,e);if(ms<best)best=ms;}
    double imad=(double)items*A*it/(best/1000.0)/1e12, dp=(double)items*A*it*4.0/(best/1000.0)/1e12;
    printf("mixed coupled-imad + dp4a: %6.2f ms -> imad %.2f + dp4a %.2f = %.2f T-MAC/s\n",
           best, imad, dp, imad+dp);
    return 0;
}

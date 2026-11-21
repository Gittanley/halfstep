#include <cstdio>
#include <mma.h>
using namespace nvcuda;
__global__ void k(int *out){
    wmma::fragment<wmma::matrix_a,16,16,16,wmma::experimental::precision::s8,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,wmma::experimental::precision::s8,wmma::row_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,int> c;
    for (int i=0;i<a.num_elements;i++) a.x[i]=1;
    for (int i=0;i<b.num_elements;i++) b.x[i]=1;
    for (int i=0;i<c.num_elements;i++) c.x[i]=0;
    wmma::mma_sync(c,a,b,c);
    out[threadIdx.x]=c.x[0];
}
int main(){int*h;cudaMalloc(&h,1024);k<<<1,32>>>(h);
    cudaError_t e=cudaGetLastError(); printf("launch: %s\n",cudaGetErrorString(e));
    if(e==cudaSuccess){int v;cudaMemcpy(&v,h,4,cudaMemcpyDeviceToHost);printf("result=%d\n",v);}
    return 0;}

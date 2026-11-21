// trainer/csrc/lut_check.cu -- device/host parity for the ternary LUT.
// Compares the generated __constant__ table against an independent
// recomputation done in CUDA, for all 256 byte values.
#include <cstdio>
#include "q1_58.cuh"

__device__ int unpack_independent(unsigned b) {
    int v[4];
    for (int i = 0; i < 4; i++) {
        int code = (b >> (2 * i)) & 3;
        v[i] = (code == 0) ? -1 : (code == 2) ? 1 : 0;   // code 1 and 3 -> 0
    }
    unsigned word = 0;
    for (int i = 0; i < 4; i++) word |= ((unsigned)(unsigned char)v[i]) << (8 * i);
    return (int)word;
}

__global__ void check(int *bad) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < 256) {
        if ((int)Q158_LUT[b] != unpack_independent((unsigned)b)) atomicAdd(bad, 1);
    }
}

int main() {
    int *d_bad; cudaMalloc(&d_bad, sizeof(int)); cudaMemset(d_bad, 0, sizeof(int));
    check<<<1, 256>>>(d_bad);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); return 1; }
    int bad = 0; cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_bad);
    if (bad) { printf("MISMATCH in %d of 256 LUT entries\n", bad); return 1; }
    printf("LUT parity OK: all 256 entries match the independent device recompute\n");
    return 0;
}

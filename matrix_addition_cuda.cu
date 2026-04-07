#include <stdio.h>
#include <time.h>
#define N 32

// GPU Kernel: each thread computes one C[row][col]
__global__ void matrixAddGPU(int *A, int *B, int *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n)
        C[row * n + col] = A[row * n + col] + B[row * n + col];
}
// CPU Version
void matrixAddCPU(int A[N][N], int B[N][N], int C[N][N]) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) C[i][j] = A[i][j] + B[i][j];
}
int main() {
    int A[N][N], B[N][N], C_cpu[N][N], C_gpu[N][N];
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++)
        { A[i][j] = i; B[i][j] = j; }        // A[i][j]=i, B[i][j]=j
    clock_t start, end;
    start = clock(); matrixAddCPU(A, B, C_cpu); end = clock();
    printf("CPU Time: %f s\n", (double)(end-start)/CLOCKS_PER_SEC);

    int *d_A, *d_B, *d_C; size_t bytes = N * N * sizeof(int);
    cudaMalloc(&d_A, bytes); cudaMalloc(&d_B, bytes); cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice);
    dim3 threads(16,16); dim3 blocks(2,2);  // 4 blocks × 256 threads
    start = clock();
    matrixAddGPU<<<blocks, threads>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    end = clock(); printf("GPU Time: %f s\n", (double)(end-start)/CLOCKS_PER_SEC);
    cudaMemcpy(C_gpu, d_C, bytes, cudaMemcpyDeviceToHost);
    for(int i=0;i<N;i++){for(int j=0;j<N;j++) printf("%3d ",C_gpu[i][j]); printf("\n");}
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}

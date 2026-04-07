#include <stdio.h>
#include <time.h>

//  Launched with 4 blocks × 256 threads = 1024 threads total
__global__ void helloGPU() {
    printf("Hello World on GPU [Block %d, Thread %d]\n",
           blockIdx.x, threadIdx.x);
}
//  CPU Version 
void helloCPU() {
    for (int i = 0; i < 1024; i++)
        printf("Hello World on CPU [Iteration %d]\n", i);
}
int main() {
    clock_t start, end;

    // Measure CPU time
    start = clock();
    helloCPU();
    end = clock();
    double cpu_time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("\n>>> CPU Time: %f seconds\n\n", cpu_time);

    // Measure GPU time
    start = clock();
    helloGPU<<<4, 256>>>();          // 4 blocks × 256 threads = 1024
    cudaDeviceSynchronize();         // Wait for GPU to finish
    end = clock();
    double gpu_time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("\n>>> GPU Time: %f seconds\n", gpu_time);
    printf(">>> Speedup : %.2fx\n",  cpu_time / gpu_time);
    return 0;
}


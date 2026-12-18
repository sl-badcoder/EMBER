//---------------------------------------------------------------------------------------
#include "cuda_runtime.h"
#include "access_pattern_sizes.h"
#include "core/helper.h" // maybe change complete path later
#include "cost_model/gpu_usage.h"
#include "cost_model/cpu_usage.h"
#include <iostream>
#include <stdio.h>
#include <vector>
#include <chrono>
#include <fstream>
using std::cout;
using std::endl;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
//---------------------------------------------------------------------------------------
__global__ void wide_range_access_kernel(uint32_t* data, size_t N, size_t width){
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i + width < N;
       i += (size_t)blockDim.x * gridDim.x) {
    uint32_t sum = data[i] + data[i + width];
    data[i] = sum * 10;
  }
}
//------------------------------------------------------------------------------------------------------------
size_t L3CACHE = 33554432;
//------------------------------------------------------------------------------------------------------------
void warmup_cache(){
    std::vector<char> val(L3CACHE, 0);
    for(int i=0;i<L3CACHE;i++){
        val[i] += 1;
    }
}
size_t MiB = (size_t)1024*1024;
size_t Gib = (size_t)1024*1024*1024;

void wide_stride_access_prefetch_memAdvise(size_t N, size_t width){
    uint32_t* data = nullptr;
    CHECK_CUDA(cudaMallocManaged(&data, N * sizeof(uint32_t), cudaMemAttachGlobal)); // allocate unified memory
    for(size_t i=0;i<N;i+=1024){
        data[i]=1;
    }
    if (N) data[N - 1] = 1;
    CHECK_CUDA(cudaDeviceSynchronize());

    int threadsPerBlock = 256;
    int blocksPerGrid = (N - width + threadsPerBlock - 1) / threadsPerBlock;
    blocksPerGrid = (blocksPerGrid > 65535) ? 65535 : blocksPerGrid;

    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;   
    loc.id   = device;  
    
    CHECK_CUDA(cudaMemAdvise((void*)data, N * sizeof(uint32_t), cudaMemAdviseSetAccessedBy, loc.id));
    CHECK_CUDA(cudaMemAdvise((void*)data, N* sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId));
    size_t free_m, total_m;
    CHECK_CUDA(cudaMemGetInfo(&free_m, &total_m));
    auto start = high_resolution_clock::now();
    CHECK_CUDA(cudaMemPrefetchAsync(data, std::min(N * sizeof(uint32_t), (size_t)(0.8 * free_m)), device, 0));

    wide_range_access_kernel<<<blocksPerGrid, threadsPerBlock>>>(data, N, width); // GPU wide-range access
    
    CHECK_CUDA(cudaDeviceSynchronize());    
    auto end = high_resolution_clock::now();
    
    long long duration = duration_cast<std::chrono::microseconds>(end - start).count();
    cout << N * sizeof(uint32_t) << "," << width << "," << duration << endl;

    CHECK_CUDA(cudaFree(data));
}

int main(int argc, char **argv){
    std::vector<size_t> values = {32, 128, 1024, 1048576};
    std::vector<size_t> sizes;
    try {
        sizes = parseAccessPatternSizes(argc, argv);
    } catch (const std::exception &ex) {
        return reportAccessPatternSizeError(ex, argv[0]);
    }

    for(auto width: values){
        for(auto sz: sizes){
            sz = (size_t)sz/(size_t)4;
            warmup_cache();
            wide_stride_access_prefetch_memAdvise(sz, width);
        }
    }
    return 0;
}
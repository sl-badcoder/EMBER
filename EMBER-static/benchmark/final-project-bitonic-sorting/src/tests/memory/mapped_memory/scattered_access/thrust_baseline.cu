//------------------------------------------------------------------------------------------------------------
#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstdlib>
//------------------------------------------------------------------------------------------------------------
#include <cuda_runtime.h>
//------------------------------------------------------------------------------------------------------------//------------------------------------------------------------------------------------------------------------
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include "../../../../include/cost_model/gpu_usage.h"
//------------------------------------------------------------------------------------------------------------
using std::cout;
using std::endl;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
//------------------------------------------------------------------------------------------------------------
size_t L3CACHE = 33554432;
//------------------------------------------------------------------------------------------------------------
void warmup_cache(){
    std::vector<char> val(L3CACHE, 0);
    for(int i=0;i<L3CACHE;i++){
        val[i] += 1;
    }
}
//------------------------------------------------------------------------------------------------------------
size_t actualPrefetchBytes(size_t N, size_t free_bytes){
    size_t buffer = 512ULL * 1024 * 1024; // 512 MiB safety buffer
    size_t safe_prefetch_bytes = (free_bytes > buffer) ? (free_bytes - buffer) : 0;

    size_t total_needed_bytes = N * sizeof(uint32_t);

    size_t actual_prefetch_bytes = std::min(total_needed_bytes, safe_prefetch_bytes);
    return actual_prefetch_bytes;
}
//------------------------------------------------------------------------------------------------------------
int main(int argc, char **argv)
{
    size_t Gib = 1024 * 1024 * 1024;
    cudaSetDeviceFlags(cudaDeviceMapHost);
    std::vector<size_t> sizes = {(size_t)1 * Gib,(size_t) 2 * Gib, (size_t)4 * Gib, (size_t)8 * Gib, (size_t)12 * Gib, (size_t)16 * Gib, (size_t) 20 * Gib,(size_t) 24 * Gib, (size_t)26 * Gib};
    for(auto sz : sizes){
        uint32_t *data = nullptr;
        uint32_t *hst_ptr = nullptr;
        sz = (size_t)sz/(size_t)8;
        printf("[NUMBER OF ELEMENTS:]%zu\n", sz);

        cudaError_t err = cudaHostAlloc(&data, sz * sizeof(uint32_t), cudaHostAllocMapped);
        
        if (err != cudaSuccess) {
            std::cerr << "cudaHostAlloc failed: " << cudaGetErrorString(err) << endl;
            return 1;
        }
        size_t actual_prefetch_bytes = actualPrefetchBytes(sz, getGPUFreeMemory());
        printf("%zu\n", actual_prefetch_bytes);
        thrust::default_random_engine rng(1337);
        thrust::uniform_int_distribution<uint32_t> dist;

        for (size_t i = 0; i < sz; ++i) {
            data[i] = dist(rng);
        }
        cout << "size: " << sz << endl;
        warmup_cache();

        auto start = high_resolution_clock::now();
        int device = 0;
        cudaGetDevice(&device);

        cudaHostGetDevicePointer(&hst_ptr, data, 0);
        thrust::sort(thrust::device, hst_ptr, hst_ptr + sz);

        cudaDeviceSynchronize(); 
        auto end = high_resolution_clock::now();

        duration<double> elapsed = duration_cast<duration<double>>(end - start);
        cout << "Sort time: " << elapsed.count() << " s" << endl;

        cudaFreeHost(hst_ptr);
        cudaFree(data);
    }

    return 0;
}
//------------------------------------------------------------------------------------------------------------

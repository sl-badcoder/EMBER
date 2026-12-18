//------------------------------------------------------------------------------------------------------------
#include <iostream>
#include "access_pattern_sizes.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
//------------------------------------------------------------------------------------------------------------
#include <cuda_runtime.h>
//------------------------------------------------------------------------------------------------------------//------------------------------------------------------------------------------------------------------------
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include "cost_model/gpu_usage.h"
//------------------------------------------------------------------------------------------------------------
using std::cout;
using std::endl;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
//------------------------------------------------------------------------------------------------------------
size_t L3CACHE = 33554432;
#define SIZE uint32_t
//------------------------------------------------------------------------------------------------------------
void warmup_cache(){
    std::vector<char> val(L3CACHE, 0);
    for(int i=0;i<L3CACHE;i++){
        val[i] += 1;
    }
}
//------------------------------------------------------------------------------------------------------------
int main(int argc, char **argv)
{
    size_t Gib = 1024 * 1024 * 1024;
    std::vector<size_t> sizes;
    try {
        sizes = parseAccessPatternSizes(argc, argv);
    } catch (const std::exception &ex) {
        return reportAccessPatternSizeError(ex, argv[0]);
    }
    for(auto sz : sizes){
        SIZE *data = nullptr;
        SIZE *hst_ptr;
        sz = (size_t)sz/(size_t)8;
        cudaError_t err_2 = cudaMalloc(&data, sz * sizeof(SIZE));
        cudaError_t err   = cudaMallocHost(&hst_ptr, sz * sizeof(SIZE));

        if (err != cudaSuccess || err_2 != cudaSuccess) {
            std::cerr << "cudaMallocHost failed: " << cudaGetErrorString(err) << endl;
            std::cerr << "cudaMalloc failed: " << cudaGetErrorString(err_2) << endl;
            return 1;
        }
        thrust::default_random_engine rng(1337);
        thrust::uniform_int_distribution<SIZE> dist;

        for (size_t i = 0; i < sz; ++i) {
            hst_ptr[i] = dist(rng);
        }
        warmup_cache();

        int device = 0;
        auto start = high_resolution_clock::now();
        cudaMemcpy(data, hst_ptr, sz * sizeof(SIZE), cudaMemcpyHostToDevice);
        thrust::sort(thrust::device, data, data + sz);

        cudaDeviceSynchronize(); 
        auto end = high_resolution_clock::now();

        cout << sz * sizeof(SIZE) << "," << duration_cast<std::chrono::microseconds>(end - start).count() << endl;
        cudaFreeHost(hst_ptr);
        cudaFree(data);
    }
    
    return 0;
}
//------------------------------------------------------------------------------------------------------------

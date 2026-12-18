//------------------------------------------------------------------------------------------------------------
#include <iostream>
#include "../../../access_pattern_sizes.h"
#include <chrono>
#include <vector>
//------------------------------------------------------------------------------------------------------------
#include "cuda_runtime.h"
#include <sys/mman.h>
//------------------------------------------------------------------------------------------------------------
using std::cout;
using std::endl;
using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
//------------------------------------------------------------------------------------------------------------
#define CHECK_CUDA(call) do {                                         \
  cudaError_t _e = (call);                                            \
  if (_e != cudaSuccess) {                                            \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
            cudaGetErrorString(_e));                                  \
    exit(1);                                                          \
  }                                                                   \
} while (0)
//------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ size_t hash64(size_t x) {
    uint64_t v = static_cast<uint64_t>(x);

    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;

    return static_cast<size_t>(v);
}
//------------------------------------------------------------------------------------------------------------
__global__ void add1(uint64_t* arr, size_t N) {
    constexpr size_t PAGE_SIZE = 4096;

    size_t num_pages = N / PAGE_SIZE;

    for (size_t page_i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         page_i < num_pages;
         page_i += (size_t)blockDim.x * gridDim.x) {

        size_t random_page = hash64(page_i) % num_pages;
        size_t offset = random_page * PAGE_SIZE;

        arr[offset] += 1;
    }
}
size_t L3CACHE = 33554432;
//------------------------------------------------------------------------------------------------------------
void warmup_cache(){
    std::vector<char> val(L3CACHE, 0);
    for(int i=0;i<L3CACHE;i++){
        val[i] += 7;
    }
}
size_t Gib = (size_t)1024*1024*1024;
int main(int argc, char **argv){
    uint64_t* data = nullptr;
    size_t size = 2 * Gib;
    std::vector<size_t> sizes;
    try {
        sizes = parseAccessPatternSizes(argc, argv);
    } catch (const std::exception &ex) {
        return reportAccessPatternSizeError(ex, argv[0]);
    }
    for(auto sz: sizes){
        sz = sz / 8;
        warmup_cache();
        CHECK_CUDA(cudaMallocManaged((void**)&data, sizeof(uint64_t) * sz, cudaMemAttachGlobal));
        for(size_t i=0;i<sz; i+=1024){
            data[i]=1;
        }
        if(sz)data[(sz)-1]=1;
        int device = 0;
        CHECK_CUDA(cudaGetDevice(&device));
        cudaMemLocation loc{};
        int blocks = (int)((sz + 255) / 256);
        blocks = std::min(blocks, 65535);
        loc.type = cudaMemLocationTypeDevice;   
        loc.id   = device;  
        cudaDeviceSynchronize();
        CHECK_CUDA (cudaMemAdvise((void*)data, sz * sizeof(uint64_t), cudaMemAdviseSetAccessedBy, loc.id));
        CHECK_CUDA(cudaMemAdvise((void*)data, sz * sizeof(uint64_t), cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId));
        size_t free_m, total_m;
        cudaMemGetInfo(&free_m, &total_m);
        auto start = high_resolution_clock::now();
        CHECK_CUDA(cudaMemPrefetchAsync(data, std::min(sz * sizeof(uint64_t),(size_t) (free_m * 0.8)), device, 0));
        add1<<< blocks, 256>>>(data, sz);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto end = high_resolution_clock::now();
        auto duration = end - start;
        cout << sz * sizeof(uint64_t) << "," << duration_cast<std::chrono::microseconds>(duration).count() << endl;

        cudaFree(data);
    }

}
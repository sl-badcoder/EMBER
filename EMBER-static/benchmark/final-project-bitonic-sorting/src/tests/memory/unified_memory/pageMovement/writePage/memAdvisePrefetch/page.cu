#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstdint>
#include <unistd.h>  

__global__ void read_one_per_page(const uint32_t* arr, size_t N_elems,
                                 size_t elemsPerPage, unsigned long long* out)
{
    const size_t numPages = (N_elems + elemsPerPage - 1) / elemsPerPage;

    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    unsigned long long sum = 0;
    for (size_t p = tid; p < numPages; p += stride) {
        const size_t idx = p * elemsPerPage;
        sum += (unsigned long long)arr[idx]; 
    }

    // prevent compiler from removing loads
    if (sum) atomicAdd(out, sum);
}
__global__ void touch_one_per_page(const uint32_t* arr, size_t N_elems, size_t elemsPerPage, unsigned long long* out){
    //constexpr size_t elemsPerPage = 4096 / sizeof(uint32_t); // 1024
    size_t numPages = (N_elems + elemsPerPage - 1) / elemsPerPage;

    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    uint64_t sum = 0;
    for(size_t p = tid; p < numPages; p += stride){
        size_t idx = p * elemsPerPage;
        if(idx < N_elems) sum += arr[idx];   
    }

    // prevent compiler from removing reads
    if (sum) atomicAdd(out, sum);
}
int main(){
    uint32_t* data = nullptr;

    size_t N = 1024ULL * 100000ULL;   
    size_t bytes = N * sizeof(uint32_t);

    cudaMallocManaged(&data, bytes);

    size_t pageBytes = (size_t)getpagesize();
    size_t elemsPerPage = pageBytes / sizeof(uint32_t);

    for (size_t i = 0; i < N; i += elemsPerPage) data[i] = 1;

    cudaGetLastError();
    printf("Managed allocation at virtual address: %p\n", data);

    unsigned long long* out = nullptr;
    cudaMallocManaged(&out, sizeof(unsigned long long));
    *out = 0;
    cudaMemPrefetchAsync(out, sizeof(unsigned long long), 0);
    //cudaMemPrefetchAsync(data, bytes, 0);
    size_t numPages = (N + elemsPerPage - 1) / elemsPerPage;
    int block = 256;
    int grid = (int)((numPages + block - 1) / block);
    if (grid > 65535) grid = 65535;

    cudaDeviceSynchronize();
    cudaProfilerStart();
    cudaMemAdvise(data, bytes, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    (cudaMemAdvise(data, bytes, cudaMemAdviseSetAccessedBy, 0));
    touch_one_per_page<<<grid, block>>>(data, N, elemsPerPage, out);
    cudaDeviceSynchronize();
    cudaProfilerStop();

    printf("out=%llu\n", (unsigned long long)*out);

    cudaFree(out);
    cudaFree(data);
    return 0;
}
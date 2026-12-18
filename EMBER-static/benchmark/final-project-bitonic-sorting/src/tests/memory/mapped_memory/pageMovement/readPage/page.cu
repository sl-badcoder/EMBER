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

    if (sum) atomicAdd(out, sum);
}
int main(){
    cudaSetDeviceFlags(cudaDeviceMapHost);

    uint32_t* h_data = nullptr; // Host pointer
    uint32_t* d_data = nullptr; // Device pointer (mapped)

    size_t N = 1024ULL * 100000ULL;
    size_t bytes = N * sizeof(uint32_t);

    cudaHostAlloc((void**)&h_data, bytes, cudaHostAllocMapped);

    cudaHostGetDevicePointer((void**)&d_data, (void*)h_data, 0);

    size_t pageBytes = (size_t)getpagesize();
    size_t elemsPerPage = pageBytes / sizeof(uint32_t);

    for (size_t i = 0; i < N; i += elemsPerPage) h_data[i] = 1;

    printf("Host address: %p | Mapped Device address: %p\n", h_data, d_data);

    unsigned long long* out = nullptr;
    cudaMallocManaged(&out, sizeof(unsigned long long));
    *out = 0;
    cudaMemPrefetchAsync(out, sizeof(unsigned long long), 0);

    size_t numPages = (N + elemsPerPage - 1) / elemsPerPage;
    int block = 256;
    int grid = (int)((numPages + block - 1) / block);
    if (grid > 65535) grid = 65535;
    read_one_per_page<<<grid, block>>>(d_data, N, elemsPerPage, out);
    cudaDeviceSynchronize();
    cudaProfilerStart();
    
    read_one_per_page<<<grid, block>>>(d_data, N, elemsPerPage, out);
    
    cudaDeviceSynchronize();
    cudaProfilerStop();

    printf("out=%llu\n", (unsigned long long)*out);

    cudaFree(out);
    cudaFreeHost(h_data); 
}
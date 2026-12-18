#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                             \
    do {                                                        \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                               \
            fprintf(stderr, "%s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                 \
        }                                                       \
    } while (0)

constexpr size_t MiB = 1024 * 1024;
constexpr size_t PAGE_SIZE = 4096;
constexpr size_t TARGET_SIZE = 2 * MiB;

// Populate managed memory on the GPU.
// Write to every 4 KiB interval.
__global__ void populate(int* data, size_t pages)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    for (size_t i = tid; i < pages; i += stride) {
        data[i * (PAGE_SIZE / sizeof(int))] = 42;
    }
}

// Perform a single memory access.
__global__ void probe(const volatile int* target, int* result)
{
    *result = target[0];
}

// Measure execution time in microseconds.
float measure(const int* target, int* result,
              cudaEvent_t start, cudaEvent_t stop)
{
    CHECK(cudaEventRecord(start));

    probe<<<1, 1>>>(target, result);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    return ms * 1000.0f;
}

int main(int argc, char** argv)
{
    // Percentage of initially available GPU memory.
    double pressure = argc > 1 ? atof(argv[1]) : 50.0;
    int trials = argc > 2 ? atoi(argv[2]) : 100;

    if (pressure < 0 || trials <= 0) {
        return EXIT_FAILURE;
    }

    CHECK(cudaSetDevice(0));

    int* resident;
    int* result;

    CHECK(cudaMalloc(&resident, sizeof(int)));
    CHECK(cudaMalloc(&result, sizeof(int)));

    // Initialize CUDA and warm up both kernels.
    populate<<<1, 1>>>(resident, 1);
    probe<<<1, 1>>>(resident, result);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // Create independent host-resident targets.
    std::vector<int*> targets(trials);

    for (int i = 0; i < trials; ++i) {
        CHECK(cudaMallocManaged(&targets[i], TARGET_SIZE));
        memset(targets[i], 1, TARGET_SIZE);
    }

    size_t free_bytes, total_bytes;
    CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    size_t filler_pages = static_cast<size_t>(
        free_bytes * pressure / 100.0 / PAGE_SIZE
    );

    size_t filler_bytes = filler_pages * PAGE_SIZE;

    fprintf(stderr, "Available GPU memory: %.2f MiB\n",
            static_cast<double>(free_bytes) / MiB);

    fprintf(stderr, "Filler allocation: %.2f MiB\n",
            static_cast<double>(filler_bytes) / MiB);

    // Establish memory pressure outside the timed region.
    int* filler = nullptr;

    if (filler_pages > 0) {
        CHECK(cudaMallocManaged(&filler, filler_bytes));

        populate<<<1024, 256>>>(filler, filler_pages);

        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
    }

    std::vector<float> baseline(trials);
    std::vector<float> fault(trials);

    // Measure accesses to GPU-resident memory.
    for (int i = 0; i < trials; ++i) {
        baseline[i] = measure(resident, result, start, stop);
    }

    // Access each host-resident allocation exactly once.
    for (int i = 0; i < trials; ++i) {
        fault[i] = measure(targets[i], result, start, stop);
    }

    // Export measurements as CSV.
    printf("pressure,trial,baseline_us,fault_us\n");

    for (int i = 0; i < trials; ++i) {
        printf("%.1f,%d,%.3f,%.3f\n",
               pressure, i, baseline[i], fault[i]);
    }

    // Keep all allocations alive until measurements finish.
    for (int* target : targets) {
        CHECK(cudaFree(target));
    }

    if (filler) {
        CHECK(cudaFree(filler));
    }

    CHECK(cudaFree(resident));
    CHECK(cudaFree(result));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return 0;
}
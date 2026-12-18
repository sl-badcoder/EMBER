
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                               \
    cudaError_t err = (call);                               \
    if (err != cudaSuccess) {                               \
        fprintf(stderr, "%s:%d: %s\n",                      \
                __FILE__, __LINE__,                         \
                cudaGetErrorString(err));                   \
        exit(EXIT_FAILURE);                                 \
    }                                                       \
} while (0)

constexpr int THREADS = 256;

// Explicit global load bypassing L1.
__device__ __forceinline__
uint32_t load_cg(const uint32_t* ptr)
{
    uint32_t value;

    asm volatile(
        "ld.global.cg.u32 %0, [%1];"
        : "=r"(value)
        : "l"(ptr)
        : "memory"
    );

    return value;
}

// Each thread processes multiple elements using coalesced loads.
__device__ __forceinline__
void read_region(const uint32_t* input,
                 uint64_t* output,
                 size_t n,
                 uint64_t repetitions)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    uint64_t checksum = 0;

    #pragma unroll 1
    for (uint64_t r = 0; r < repetitions; ++r) {
        for (size_t i = tid; i < n; i += stride) {
            checksum += load_cg(input + i);
        }
    }

    output[tid] = checksum;
}

// Separate kernel names simplify Nsight Compute profiling.
__global__
void cold_read(const uint32_t* input,
               uint64_t* output,
               size_t n)
{
    read_region(input, output, n, 1);
}

__global__
void warm_read(const uint32_t* input,
               uint64_t* output,
               size_t n,
               uint64_t repetitions)
{
    read_region(input, output, n, repetitions);
}

std::string read_parameter(const std::string& name)
{
    std::ifstream file(
        "/sys/module/nvidia_uvm/parameters/" + name
    );

    std::string value;

    if (!(file >> value))
        return "unavailable";

    return value;
}

void advise_location(void* ptr, size_t bytes,
                     cudaMemoryAdvise advice, int device)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location{};

    location.type = device == cudaCpuDeviceId
        ? cudaMemLocationTypeHost
        : cudaMemLocationTypeDevice;

    location.id = device == cudaCpuDeviceId ? 0 : device;

    CUDA_CHECK(cudaMemAdvise(
        ptr, bytes, advice, location
    ));
#else
    CUDA_CHECK(cudaMemAdvise(
        ptr, bytes, advice, device
    ));
#endif
}

void prefetch_gpu(void* ptr, size_t bytes, int device)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location{};
    location.type = cudaMemLocationTypeDevice;
    location.id = device;

    CUDA_CHECK(cudaMemPrefetchAsync(
        ptr, bytes, location, 0, nullptr
    ));
#else
    CUDA_CHECK(cudaMemPrefetchAsync(
        ptr, bytes, device, nullptr
    ));
#endif
}

uint64_t get_checksum(uint64_t* output, size_t count)
{
    std::vector<uint64_t> host(count);

    CUDA_CHECK(cudaMemcpy(
        host.data(), output,
        count * sizeof(uint64_t),
        cudaMemcpyDeviceToHost
    ));

    uint64_t sum = 0;

    for (uint64_t value : host)
        sum += value;

    return sum;
}

int main(int argc, char** argv)
{
    constexpr int device = 0;

    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int l2_size = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(
        &l2_size, cudaDevAttrL2CacheSize, device
    ));

    // Allows the execution script to query the L2 size.
    if (argc == 2 && std::string(argv[1]) == "--l2") {
        printf("%d\n", l2_size);
        return EXIT_SUCCESS;
    }

    if (argc != 4) {
        fprintf(stderr,
            "Usage: %s mapped|resident bytes repetitions\n",
            argv[0]);
        return EXIT_FAILURE;
    }

    std::string mode = argv[1];

    if (mode != "mapped" && mode != "resident")
        return EXIT_FAILURE;

    size_t bytes = std::stoull(argv[2]);
    uint64_t repetitions = std::stoull(argv[3]);

    if (bytes == 0 || bytes % sizeof(uint32_t) != 0 ||
        repetitions == 0 || l2_size <= 0) {
        fprintf(stderr, "Invalid benchmark parameters\n");
        return EXIT_FAILURE;
    }

    int concurrent_managed = 0;

    CUDA_CHECK(cudaDeviceGetAttribute(
        &concurrent_managed,
        cudaDevAttrConcurrentManagedAccess,
        device
    ));

    if (!concurrent_managed) {
        fprintf(stderr,
            "Concurrent managed access is required\n");
        return EXIT_FAILURE;
    }

    std::string caching = read_parameter(
        "uvm_exp_gpu_cache_sysmem"
    );

    std::string migration = read_parameter(
        "uvm_perf_access_counter_migration_enable"
    );

    if (mode == "mapped" &&
        caching != "0" && caching != "1") {
        fprintf(stderr,
            "Cannot determine system-memory caching mode\n");
        return EXIT_FAILURE;
    }

    // Do not change the module parameter.
    // Refuse mapped experiments if promotion is not disabled.
    if (mode == "mapped" && migration != "0") {
        fprintf(stderr,
            "Access-counter migration must be disabled.\n"
            "Current parameter value: %s\n",
            migration.c_str());
        return EXIT_FAILURE;
    }

    std::string config = mode == "resident"
        ? "resident"
        : "mapped_cache_" + caching;

    size_t n = bytes / sizeof(uint32_t);

    uint32_t* input = nullptr;

    CUDA_CHECK(cudaMallocManaged(&input, bytes));

    if (mode == "mapped") {
        advise_location(
            input, bytes,
            cudaMemAdviseSetPreferredLocation,
            cudaCpuDeviceId
        );
    }

    // CPU initialization with non-uniform input values.
    uint64_t expected = 0;

    for (size_t i = 0; i < n; ++i) {
        input[i] = 1 + (i % 251);
        expected += input[i];
    }

    // Keep launch configuration constant across sizes.
    int blocks = prop.multiProcessorCount * 8;
    size_t workers = size_t(blocks) * THREADS;

    // Separate device-resident checksum buffers.
    uint64_t* cold_output = nullptr;
    uint64_t* warm_output = nullptr;

    CUDA_CHECK(cudaMalloc(
        &cold_output, workers * sizeof(uint64_t)
    ));

    CUDA_CHECK(cudaMalloc(
        &warm_output, workers * sizeof(uint64_t)
    ));

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float migration_ms = 0;

    if (mode == "mapped") {
        advise_location(
            input, bytes,
            cudaMemAdviseSetAccessedBy,
            device
        );

        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        CUDA_CHECK(cudaEventRecord(start));

        prefetch_gpu(input, bytes, device);

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        CUDA_CHECK(cudaEventElapsedTime(
            &migration_ms, start, stop
        ));
    }

    // Initial traversal.
    CUDA_CHECK(cudaEventRecord(start));

    cold_read<<<blocks, THREADS>>>(
        input, cold_output, n
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float cold_ms = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &cold_ms, start, stop
    ));

    // No CPU access to input between the two kernels.
    // Repeated traversal of the same memory region.
    CUDA_CHECK(cudaEventRecord(start));

    warm_read<<<blocks, THREADS>>>(
        input, warm_output, n, repetitions
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float warm_ms = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &warm_ms, start, stop
    ));

    uint64_t cold_sum = get_checksum(
        cold_output, workers
    );

    uint64_t warm_sum = get_checksum(
        warm_output, workers
    );

    bool cold_ok = cold_sum == expected;
    bool warm_ok = warm_sum == expected * repetitions;

    double ratio = double(bytes) / l2_size;

    double cold_bw = double(bytes)
        / (double(cold_ms) * 1e6);

    double warm_bw = double(bytes) * repetitions
        / (double(warm_ms) * 1e6);

    fprintf(stderr,
        "Input range: %p, %zu bytes\n",
        static_cast<void*>(input), bytes);

    fprintf(stderr,
        "Configuration: %s\n", config.c_str());

    fprintf(stderr,
        "Access-counter migration: %s\n",
        migration.c_str());

    fprintf(stderr,
        "Residency verification: external trace required\n");

    // CSV records. The runner writes the header.
    auto print_row = [&](const char* phase,
                         uint64_t repeats,
                         float ms,
                         double bandwidth,
                         bool correct) {
        printf(
            "\"%s\",%s,%s,%s,%d,%zu,%.8f,%s,"
            "%llu,%.6f,%.6f,%.6f,%d\n",
            prop.name,
            config.c_str(),
            caching.c_str(),
            migration.c_str(),
            l2_size,
            bytes,
            ratio,
            phase,
            static_cast<unsigned long long>(repeats),
            ms,
            bandwidth,
            migration_ms,
            int(correct)
        );
    };

    print_row("cold", 1, cold_ms, cold_bw, cold_ok);

    print_row("warm", repetitions,
              warm_ms, warm_bw, warm_ok);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(cold_output));
    CUDA_CHECK(cudaFree(warm_output));
    CUDA_CHECK(cudaFree(input));

    return cold_ok && warm_ok
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}


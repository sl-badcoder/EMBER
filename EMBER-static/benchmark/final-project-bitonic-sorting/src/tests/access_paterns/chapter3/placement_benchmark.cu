#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <unistd.h>

constexpr size_t MiB = 1024ULL * 1024ULL;
constexpr int THREADS = 256;
constexpr int BLOCKS = 256;

using Clock = std::chrono::steady_clock;

#define CHECK(call)                                              \
    do {                                                         \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                                \
            fprintf(stderr, "%s:%d: %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(err));  \
            throw std::runtime_error("CUDA operation failed");    \
        }                                                        \
    } while (0)

// RAII cleanup, including error paths.
struct Resources {
    uint32_t* data = nullptr;
    uint64_t* output = nullptr;
    cudaStream_t stream = nullptr;

    ~Resources()
    {
        if (stream)
            cudaStreamSynchronize(stream);

        if (data)
            cudaFree(data);

        if (output)
            cudaFree(output);

        if (stream)
            cudaStreamDestroy(stream);
    }
};

// Compatible with CUDA 12 and CUDA 13.
void prefetch(
    void* ptr,
    size_t bytes,
    int device,
    cudaStream_t stream)
{
    if (bytes == 0)
        return;

#if CUDART_VERSION >= 13000
    cudaMemLocation location{};

    if (device == cudaCpuDeviceId) {
        location.type = cudaMemLocationTypeHost;
        location.id = 0;
    } else {
        location.type = cudaMemLocationTypeDevice;
        location.id = device;
    }

    CHECK(cudaMemPrefetchAsync(
        ptr, bytes, location, 0, stream));
#else
    CHECK(cudaMemPrefetchAsync(
        ptr, bytes, device, stream));
#endif
}

// Identical kernel for both placement strategies.
__global__ void sequential_read(
    const uint32_t* data,
    size_t elements,
    uint64_t* output)
{
    const size_t tid =
        blockIdx.x * blockDim.x + threadIdx.x;

    const size_t stride =
        gridDim.x * blockDim.x;

    uint64_t sum = 0;

    for (size_t i = tid; i < elements; i += stride) {
        sum += data[i];
    }

    output[tid] = sum;
}

double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(
        end - start).count();
}

struct Measurement {
    double prefetch_ms;
    double kernel_ms;
    double total_ms;
};

// Restore host residency and dirty the allocation on the CPU.
// Entirely outside the timed interval.
void restore_host(
    uint32_t* data,
    size_t bytes,
    cudaStream_t stream)
{
    prefetch(data, bytes, cudaCpuDeviceId, stream);

    CHECK(cudaStreamSynchronize(stream));

    const size_t elements = bytes / sizeof(uint32_t);

    volatile uint32_t* host_data = data;

    for (size_t i = 0; i < elements; ++i) {
        host_data[i] = 1;
    }
}

Measurement measure(
    Resources& r,
    size_t total_bytes,
    size_t accessed_bytes,
    int device,
    bool coarse)
{
    if (accessed_bytes > total_bytes ||
        accessed_bytes % sizeof(uint32_t) != 0) {
        throw std::runtime_error("Invalid access range");
    }

    const size_t prefetch_bytes =
        coarse ? total_bytes : accessed_bytes;

    const size_t accessed_elements =
        accessed_bytes / sizeof(uint32_t);

    // Untimed residency reset and initialization.
    restore_host(r.data, total_bytes, r.stream);

    const auto start = Clock::now();

    // Phase 1: Prefetch.
    prefetch(
        r.data,
        prefetch_bytes,
        device,
        r.stream);

    if (prefetch_bytes > 0) {
        CHECK(cudaStreamSynchronize(r.stream));
    }

    const auto prefetch_end = Clock::now();

    // Phase 2: Identical kernel execution.
    sequential_read<<<BLOCKS, THREADS, 0, r.stream>>>(
        r.data,
        accessed_elements,
        r.output);

    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(r.stream));

    const auto end = Clock::now();

    return {
        prefetch_bytes == 0
            ? 0.0
            : elapsed_ms(start, prefetch_end),

        elapsed_ms(prefetch_end, end),
        elapsed_ms(start, end)
    };
}

size_t parse_positive(const char* argument)
{
    if (!argument || *argument < '0' || *argument > '9') {
        throw std::runtime_error("Invalid numeric argument");
    }

    errno = 0;
    char* end = nullptr;

    unsigned long long value =
        std::strtoull(argument, &end, 10);

    if (errno != 0 ||
        *end != '\0' ||
        value == 0 ||
        value > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("Invalid numeric argument");
    }

    return static_cast<size_t>(value);
}

int main(int argc, char** argv)
{
    try {
        if (argc > 3) {
            fprintf(stderr,
                "Usage: %s [dataset_MiB] [repetitions]\n",
                argv[0]);

            return EXIT_FAILURE;
        }

        const size_t dataset_mib =
            argc > 1 ? parse_positive(argv[1]) : 256;

        const size_t repetitions =
            argc > 2 ? parse_positive(argv[2]) : 5;

        if (dataset_mib >
                std::numeric_limits<size_t>::max() / MiB ||
            repetitions > 1000) {
            throw std::runtime_error(
                "Dataset size or repetition count too large");
        }

        const size_t bytes = dataset_mib * MiB;
        const size_t elements = bytes / sizeof(uint32_t);

        // Respect CUDA_VISIBLE_DEVICES.
        int device = 0;
        CHECK(cudaGetDevice(&device));

        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop, device));

        if (!prop.managedMemory ||
            !prop.concurrentManagedAccess) {
            throw std::runtime_error(
                "Required managed-memory support unavailable");
        }

        // Initialize CUDA context before checking free memory.
        CHECK(cudaFree(nullptr));

        size_t free_vram = 0;
        size_t total_vram = 0;

        CHECK(cudaMemGetInfo(&free_vram, &total_vram));

        // Conservative safety limits.
        const size_t vram_limit = free_vram / 2;

        const long available_pages =
            sysconf(_SC_AVPHYS_PAGES);

        const long host_page_size =
            sysconf(_SC_PAGESIZE);

        if (available_pages <= 0 || host_page_size <= 0) {
            throw std::runtime_error(
                "Cannot determine available host memory");
        }

        const long double free_ram =
            static_cast<long double>(available_pages)
            * host_page_size;

        if (bytes > vram_limit) {
            throw std::runtime_error(
                "Dataset exceeds 50% of currently free VRAM");
        }

        if (static_cast<long double>(bytes) > free_ram / 2) {
            throw std::runtime_error(
                "Dataset exceeds 50% of available host RAM");
        }

        fprintf(stderr, "GPU: %s\n", prop.name);
        fprintf(stderr, "Dataset: %zu MiB\n", dataset_mib);
        fprintf(stderr, "Free VRAM: %zu MiB\n",
                free_vram / MiB);
        fprintf(stderr, "Repetitions: %zu\n", repetitions);

        Resources r;

        CHECK(cudaStreamCreateWithFlags(
            &r.stream, cudaStreamNonBlocking));

        CHECK(cudaMalloc(
            &r.output,
            BLOCKS * THREADS * sizeof(uint64_t)));

        CHECK(cudaMallocManaged(&r.data, bytes));

        // Initialize the entire dataset on the CPU.
        restore_host(r.data, bytes, r.stream);

        // Untimed warm-up for both strategies.
        measure(r, bytes, bytes / 2, device, true);
        measure(r, bytes, bytes / 2, device, false);

        printf(
            "dataset_bytes,"
            "fraction_pct,"
            "accessed_bytes,"
            "prefetched_bytes,"
            "strategy,"
            "repetition,"
            "prefetch_ms,"
            "kernel_ms,"
            "total_ms\n");

        for (int fraction = 0; fraction <= 100; fraction += 10) {

            // Avoid overflow from elements * fraction.
            const size_t accessed_elements =
                (elements / 10) * (fraction / 10)
                + ((elements % 10) * (fraction / 10)) / 10;

            const size_t accessed_bytes =
                accessed_elements * sizeof(uint32_t);

            for (size_t rep = 0; rep < repetitions; ++rep) {

                // Alternate order to reduce systematic bias.
                for (int order = 0; order < 2; ++order) {

                    const bool coarse =
                        ((rep + order) % 2 == 0);

                    const Measurement m = measure(
                        r,
                        bytes,
                        accessed_bytes,
                        device,
                        coarse);

                    printf(
                        "%zu,%d,%zu,%zu,%s,%zu,"
                        "%.6f,%.6f,%.6f\n",
                        bytes,
                        fraction,
                        accessed_bytes,
                        coarse ? bytes : accessed_bytes,
                        coarse ? "coarse" : "fine",
                        rep,
                        m.prefetch_ms,
                        m.kernel_ms,
                        m.total_ms);

                    fflush(stdout);
                }
            }
        }

        return EXIT_SUCCESS;

    } catch (const std::exception& e) {
        fprintf(stderr, "Benchmark aborted: %s\n", e.what());
        return EXIT_FAILURE;
    }
}

#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x)                                            \
    do                                                      \
    {                                                       \
        cudaError_t e = (x);                                \
        if (e != cudaSuccess)                               \
        {                                                   \
            fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
            exit(1);                                        \
        }                                                   \
    } while (0)

constexpr size_t PAGE_SIZE = 4096;
constexpr size_t WORDS_PER_PAGE = PAGE_SIZE / sizeof(uint64_t);

const int RANDOMNESS[] = {0, 10, 25, 50, 75, 100};
const int ACCESSES[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

__global__ void access_kernel(
    const uint64_t *data,
    const uint32_t *order,
    size_t pages,
    int accesses_per_page,
    unsigned long long *sink)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= pages)
        return;

    size_t page = order[i];
    unsigned long long sum = 0;

    for (int a = 0; a < accesses_per_page; a++)
    {
        size_t offset =
            ((size_t)a * WORDS_PER_PAGE) /
            accesses_per_page;

        sum += data[page * WORDS_PER_PAGE + offset];
    }

    atomicAdd(sink, sum);
}

// 0%   -> fully sequential
// 100% -> fully shuffled
//
// At e.g. 10%, only 10% of page positions are shuffled.
std::vector<uint32_t> make_order(
    size_t pages,
    int randomness)
{
    std::vector<uint32_t> order(pages);
    std::iota(order.begin(), order.end(), 0);

    if (randomness == 0)
        return order;

    std::mt19937 rng(1234 + randomness);

    if (randomness == 100)
    {
        std::shuffle(order.begin(), order.end(), rng);
        return order;
    }

    size_t n = pages * randomness / 100;

    if (n < 2)
        return order;

    std::vector<uint32_t> positions(pages);
    std::iota(positions.begin(), positions.end(), 0);

    std::shuffle(
        positions.begin(),
        positions.end(),
        rng);

    positions.resize(n);

    std::vector<uint32_t> values;
    values.reserve(n);

    for (auto p : positions)
        values.push_back(order[p]);

    std::shuffle(
        values.begin(),
        values.end(),
        rng);

    for (size_t i = 0; i < n; i++)
        order[positions[i]] = values[i];

    return order;
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        printf("Usage: %s <percent-of-VRAM>\n", argv[0]);
        printf("Example: %s 130\n", argv[0]);
        return 1;
    }

    double percentage = atof(argv[1]);

    if (percentage <= 0)
    {
        fprintf(stderr, "Percentage must be > 0\n");
        return 1;
    }

    size_t free_mem, total_mem;
    CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    size_t bytes =
        (size_t)(total_mem * percentage / 100.0);

    bytes -= bytes % PAGE_SIZE;

    size_t pages = bytes / PAGE_SIZE;

    printf("Allocation: %.2f GiB\n",
           bytes / 1024.0 / 1024.0 / 1024.0);

    printf("Pages: %zu\n", pages);

    // ------------------------------------------------------------
    // Result file
    // ------------------------------------------------------------

    char filename[128];

    snprintf(
        filename,
        sizeof(filename),
        "microbench_%.0f.csv",
        percentage);

    std::ofstream csv(filename);

    if (!csv.is_open())
    {
        fprintf(stderr,
                "Could not create %s\n",
                filename);
        return 1;
    }

    csv << "randomness,"
        "accesses_per_page,"
        "bytes_per_page,"
        "runtime_ms,"
        "overhead_static_ms,"
        "total_ms\n";

    // ------------------------------------------------------------
    // Managed workload
    // ------------------------------------------------------------

    uint64_t *data;

    CHECK(cudaMallocManaged(&data, bytes));

    // CPU initialization.
    for (size_t i = 0;
         i < bytes / sizeof(uint64_t);
         i++)
    {
        data[i] = i;
    }

// ------------------------------------------------------------
// Apply your policy here
// ------------------------------------------------------------

/*
 * STATIC / ADAPTIVE POLICY GOES HERE.
 *
 * Example:
 *
 * cudaMemAdvise(...);
 * cudaMemPrefetchAsync(...);
 * cudaDeviceSynchronize();
 */
double overhead_static_ms = 0.0;

#ifdef STATIC
    auto static_start = std::chrono::steady_clock::now();

    int device = 0;
    CHECK(cudaGetDevice(&device));

    CHECK(cudaMemAdvise(
        data,
        bytes,
        cudaMemAdviseSetPreferredLocation,
        cudaCpuDeviceId));

    CHECK(cudaMemAdvise(
        data,
        bytes,
        cudaMemAdviseSetAccessedBy,
        device));

    size_t free_m, total_m;
    CHECK(cudaMemGetInfo(&free_m, &total_m));

    size_t prefetch_bytes =
        std::min(bytes, (size_t)(free_m * 0.9));

    CHECK(cudaMemPrefetchAsync(
        data,
        prefetch_bytes,
        device,
        0));

    // Wait until the actual prefetch has completed.
    CHECK(cudaDeviceSynchronize());

    auto static_end = std::chrono::steady_clock::now();

    overhead_static_ms =
        std::chrono::duration<double, std::milli>(
            static_end - static_start).count();

    printf("Static policy overhead: %.3f ms\n",
           overhead_static_ms);
#endif

    // ------------------------------------------------------------
    // Page order
    // ------------------------------------------------------------

    uint32_t *d_order;

    CHECK(cudaMalloc(&d_order, pages * sizeof(uint32_t)));

    unsigned long long *sink;

    CHECK(cudaMalloc(&sink, sizeof(unsigned long long)));

    // ------------------------------------------------------------
    // Run complete sweep
    // ------------------------------------------------------------
    const char *env_randomness = std::getenv("MICRO_RANDOMNESS");
    const char *env_sweeps     = std::getenv("MICRO_SWEEPS");

    for (int randomness : RANDOMNESS)
    {
        if (env_randomness && randomness != atoi(env_randomness)) continue;

        auto order =
            make_order(pages, randomness);

        CHECK(cudaMemcpy(d_order, order.data(), pages * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (int accesses : ACCESSES)
        {
            if (env_sweeps && accesses != atoi(env_sweeps)) continue;

            CHECK(cudaMemset(sink, 0, sizeof(unsigned long long)));

            cudaEvent_t start, stop;

            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));

            int threads = 256;

            int blocks = (pages + threads - 1) / threads;

            CHECK(cudaEventRecord(start));

            access_kernel<<<blocks, threads>>>(
                data,
                d_order,
                pages,
                accesses,
                sink);

            CHECK(cudaGetLastError());

            CHECK(cudaEventRecord(stop));

            CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;

            CHECK(cudaEventElapsedTime(
                &ms,
                start,
                stop));

            size_t bytes_per_page =
                accesses * sizeof(uint64_t);

            // Write CSV result.
            double total_ms = ms + overhead_static_ms;

            csv
                << randomness << ","
                << accesses << ","
                << bytes_per_page << ","
                << ms << ","
                << overhead_static_ms << ","
                << total_ms << "\n";
            csv.flush();

            // Console progress.
            printf(
                "randomness=%3d%% "
                "accesses/page=%3d "
                "bytes/page=%4zu "
                "runtime=%.3f ms\n",
                randomness,
                accesses,
                bytes_per_page,
                ms);
            printf(
                "RESULT,%d,%d,%.6f\n",
                randomness,
                accesses,
                ms);

            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
        }
    }

    // ------------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------------

    csv.close();

    CHECK(cudaFree(sink));
    CHECK(cudaFree(d_order));
    CHECK(cudaFree(data));

    printf("\nResults saved to: %s\n", filename);

    return 0;
}
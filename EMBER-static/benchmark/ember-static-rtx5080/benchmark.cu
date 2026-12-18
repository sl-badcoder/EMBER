#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1024ull * 1024;
constexpr size_t ALIGN = 2 * MiB;
constexpr int THREADS = 256;

static void check(cudaError_t result, const char* expr) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(result));
}
#define CUDA(x) check((x), #x)
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

#if CUDART_VERSION >= 13000
static cudaMemLocation location(int dev) {
    cudaMemLocation l{};
    l.type = dev == cudaCpuDeviceId ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    l.id = dev == cudaCpuDeviceId ? 0 : dev;
    return l;
}
static void advise(void* p, size_t n, cudaMemoryAdvise a, int dev) {
    CUDA(cudaMemAdvise(p, n, a, location(dev)));
}
static void prefetch(void* p, size_t n, int dev) {
    CUDA(cudaMemPrefetchAsync(p, n, location(dev), 0, 0));
}
#else
static void advise(void* p, size_t n, cudaMemoryAdvise a, int dev) {
    CUDA(cudaMemAdvise(p, n, a, dev));
}
static void prefetch(void* p, size_t n, int dev) {
    CUDA(cudaMemPrefetchAsync(p, n, dev, 0));
}
#endif

// All placement variants use the exact same coalesced, read-only kernel.
// Each thread keeps its own 64-bit checksum; no atomic operations are needed.
__global__ void scan(const uint32_t* data, size_t n, uint64_t* sums) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint64_t sum = 0;
    for (size_t i = tid; i < n; i += stride)
        sum += data[i];
    sums[tid] += sum;
}

struct Range { size_t offset; size_t bytes; };
struct Config {
    std::string kind, mode;
    size_t total = 24 * 1024 * MiB;
    size_t window = 3 * 1024 * MiB;
    size_t headroom = 256 * MiB;
    int drift = 0, phases = 8, hot_passes = 8, device = 0;
    std::string prefetch_scope = "fit", prefix_preferred = "device";
};
static unsigned long long number(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected a nonnegative integer: " + value);
    return std::stoull(value);
}
static size_t bytes(const std::string& value) {
    auto n = number(value);
    if (n > std::numeric_limits<size_t>::max() / MiB)
        throw std::runtime_error("Size overflow");
    return size_t(n) * MiB;
}
static int integer(const std::string& value) {
    auto n = number(value);
    if (n > std::numeric_limits<int>::max()) throw std::runtime_error("Integer overflow");
    return int(n);
}
static Config parse(int argc, char** argv) {
    if (argc < 3) throw std::runtime_error(
        "Usage: benchmark drift|hotcold uvm|prefetch|mapped|mixte "
        "[--total-mib N] [--window-mib N] [--drift N] [--phases N] "
        "[--hot-passes N] [--headroom-mib N] [--prefetch-scope fit|hot|all] "
        "[--prefix-preferred host|device] [--device N]");
    Config c;
    c.kind = argv[1]; c.mode = argv[2];
    if (c.kind == "hotcold") c.window = 8 * 1024 * MiB;
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 == argc) throw std::runtime_error("Missing value for " + std::string(argv[i]));
        std::string k = argv[i], v = argv[i+1];
        if (k == "--total-mib") c.total = bytes(v);
        else if (k == "--window-mib") c.window = bytes(v);
        else if (k == "--headroom-mib") c.headroom = bytes(v);
        else if (k == "--drift") c.drift = integer(v);
        else if (k == "--phases") c.phases = integer(v);
        else if (k == "--hot-passes") c.hot_passes = integer(v);
        else if (k == "--device") c.device = integer(v);
        else if (k == "--prefetch-scope") c.prefetch_scope = v;
        else if (k == "--prefix-preferred") c.prefix_preferred = v;
        else throw std::runtime_error("Unknown option: " + k);
    }
    if (c.kind != "drift" && c.kind != "hotcold") throw std::runtime_error("Unknown benchmark");
    if (c.mode != "uvm" && c.mode != "prefetch" && c.mode != "mapped" && c.mode != "mixte")
        throw std::runtime_error("Unknown variant");
    if (!c.window || c.window > c.total || c.total % ALIGN || c.window % ALIGN)
        throw std::runtime_error("Total and window must be positive multiples of 2 MiB; window <= total");
    if (c.drift > 100 || c.phases < 1 || c.phases > 10000 ||
        c.hot_passes < 2 || c.hot_passes > 10000)
        throw std::runtime_error("Invalid drift, phases or hot-passes");
    if (c.prefetch_scope != "fit" && c.prefetch_scope != "hot" && c.prefetch_scope != "all")
        throw std::runtime_error("Prefetch scope must be fit, hot or all");
    if (c.prefix_preferred != "host" && c.prefix_preferred != "device")
        throw std::runtime_error("Prefix preferred location must be host or device");
    return c;
}

static std::vector<Range> ranges(const Config& c) {
    std::vector<Range> r;
    if (c.kind == "drift") {
        // Round the shift down to a 2 MiB boundary.
        const size_t step = (c.window / ALIGN * size_t(c.drift) / 100) * ALIGN;
        if (step && size_t(c.phases - 1) > (c.total - c.window) / step)
            throw std::runtime_error("Sliding window exceeds allocation");
        for (int i = 0; i < c.phases; ++i) r.push_back({size_t(i)*step, c.window});
    } else {
        // Exactly hot_passes reads of the same prefix; exactly one scan of
        // the disjoint cold suffix, divided among the gaps between hot reads.
        const size_t cold_units = (c.total - c.window) / ALIGN;
        for (int i = 0; i < c.hot_passes; ++i) {
            r.push_back({0,c.window});
            if (i + 1 < c.hot_passes) {
                size_t a = cold_units * size_t(i) / size_t(c.hot_passes-1);
                size_t b = cold_units * size_t(i+1) / size_t(c.hot_passes-1);
                if (b > a) r.push_back({c.window + a*ALIGN, (b-a)*ALIGN});
            }
        }
    }
    return r;
}

// Chapter 5 prefix placement policy, reconstructed from the confirmed advice sequence.
// Replace this function if the original implementation uses different capacity accounting.
static size_t place(uint32_t* p, const Config& c, size_t available) {
    if (c.mode == "uvm") return 0;
    const size_t fit = std::min(c.total, available > c.headroom
        ? (available - c.headroom) / ALIGN * ALIGN : size_t(0));
    if (c.mode == "prefetch") {
        size_t n = c.prefetch_scope == "all" ? c.total :
            (c.prefetch_scope == "hot" ? c.window : fit);
        if (!n) throw std::runtime_error("No room for prefetch prefix");
        prefetch(p, n, c.device);
        CUDA(cudaDeviceSynchronize());
        return n;
    }
    // CPU first touch precedes advice. Establish GPU accessibility of host memory.
    advise(p, c.total, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    advise(p, c.total, cudaMemAdviseSetAccessedBy, c.device);
    if (c.mode == "mapped") {
        CUDA(cudaDeviceSynchronize());
        return 0;
    }
    const size_t n = fit;
    if (!n) throw std::runtime_error("No room for MIXTE-static prefix");
    if (c.prefix_preferred == "device")
        advise(p, n, cudaMemAdviseSetPreferredLocation, c.device);
    prefetch(p, n, c.device);
    CUDA(cudaDeviceSynchronize());
    return n;
}

int main(int argc, char** argv) {
    try {
        Config c = parse(argc, argv);
        const auto work = ranges(c);
        CUDA(cudaSetDevice(c.device));
        CUDA(cudaFree(nullptr)); // initialize context outside timing
        cudaDeviceProp props{};
        CUDA(cudaGetDeviceProperties(&props, c.device));
        int concurrent = 0, driver = 0, runtime = 0;
        CUDA(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, c.device));
        CUDA(cudaDriverGetVersion(&driver));
        CUDA(cudaRuntimeGetVersion(&runtime));
        if (!props.managedMemory || !concurrent)
            throw std::runtime_error("GPU does not support required concurrent managed memory");
        const int blocks = props.multiProcessorCount * 8;
        const size_t nt = size_t(blocks)*THREADS;
        uint64_t* sums = nullptr;
        CUDA(cudaMalloc(&sums, nt*sizeof(uint64_t)));
        CUDA(cudaMemset(sums, 0, nt*sizeof(uint64_t)));
        // Warm only the kernel/context using a tiny device allocation.
        uint32_t* warm = nullptr;
        CUDA(cudaMalloc(&warm, sizeof(uint32_t)));
        CUDA(cudaMemset(warm, 0, sizeof(uint32_t)));
        scan<<<blocks,THREADS>>>(warm, 1, sums);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaFree(warm));

        uint32_t* p = nullptr;
        CUDA(cudaMallocManaged(&p, c.total));
        auto start = Clock::now();
        // Host first-touch all pages, without allocating a second host buffer.
        std::fill_n(p, c.total / sizeof(uint32_t), uint32_t(1));
        double init_s = seconds(start);
        size_t free_before = 0, total_device = 0;
        CUDA(cudaMemGetInfo(&free_before, &total_device));

        start = Clock::now();
        const size_t prefetched = place(p, c, free_before);
        const double setup_s = seconds(start);

        size_t free_after = 0, ignored = 0;
        CUDA(cudaMemGetInfo(&free_after, &ignored));
        uint64_t expected = 0;
        start = Clock::now();
        for (auto r : work) {
            scan<<<blocks,THREADS>>>(p+r.offset/sizeof(uint32_t), r.bytes/sizeof(uint32_t), sums);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            expected += r.bytes/sizeof(uint32_t);
        }
        const double exec_s = seconds(start);
        std::vector<uint64_t> host(nt);
        CUDA(cudaMemcpy(host.data(), sums, nt*sizeof(uint64_t), cudaMemcpyDeviceToHost));
        uint64_t actual = 0;
        for (auto n : host) actual += n;
        if (actual != expected) throw std::runtime_error("Checksum mismatch");
        CUDA(cudaFree(p));
        CUDA(cudaFree(sums));
        // One machine-readable row, only after successful validation.
        std::cout << std::setprecision(12)
                  << c.kind << ',' << c.mode << ',' << c.total/MiB << ',' << c.window/MiB
                  << ',' << c.drift << ',' << c.phases << ',' << c.hot_passes
                  << ',' << c.headroom/MiB << ',' << c.prefetch_scope << ',' << c.prefix_preferred
                  << ',' << c.device << ',' << total_device/MiB << ',' << free_before/MiB
                  << ',' << free_after/MiB << ',' << prefetched/MiB
                  << ',' << init_s << ',' << setup_s << ',' << exec_s << ',' << setup_s+exec_s
                  << ',' << expected*sizeof(uint32_t) << ',' << actual << ',' << driver << ',' << runtime
                  << ',' << props.major << '.' << props.minor << ',' << '"' << props.name << '"' << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Benchmark failed: " << e.what() << '\n';
        return 1;
    }
}

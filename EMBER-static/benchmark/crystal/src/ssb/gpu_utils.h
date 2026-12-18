#pragma once
#include <chrono>
#include <iomanip>
#include <iostream>
//#define PREF
#define COPY
#define SETUP_TIMING() cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);

#define TIME_FUNC(f,t) { \
    cudaEventRecord(start, 0); \
    f; \
    cudaEventRecord(stop, 0); \
    cudaEventSynchronize(stop); \
    cudaEventElapsedTime(&t, start,stop); \
}

#define CLEANUP(vec) if(vec)CubDebugExit(g_allocator.DeviceFree(vec))

#define ALLOCATE(vec,size) CubDebugExit(g_allocator.DeviceAllocate((void**)&vec, size))

inline double& prefetchAdviseTimeMs() {
  static double elapsed_ms = 0.0;
  return elapsed_ms;
}

// Timing contract for every SSB query:
// - query_time_seconds starts after all explicit prefetch/advice calls have
//   completed and includes any demand migrations triggered while querying.
// - prefetchAdviseTimeMs() is the wall-clock sum of only the explicit
//   prefetch/advice sections in loadToManaged(). Managed allocation, the host
//   memcpy and dataset file I/O are intentionally excluded.
// - the final field is exactly query time plus explicit prefetch/advice time.
inline void printQueryTimingCsv(const char* query_type, double query_time_seconds) {
  const double query_time_ms = query_time_seconds * 1000.0;
  const double prefetch_advise_time_ms = prefetchAdviseTimeMs();

  std::cerr << "query_type,query_runtime_including_demand_migration_ms,"
               "explicit_prefetch_advise_runtime_ms,optimization_plus_query_runtime_ms"
            << std::endl;
  std::cerr << query_type << ","
            << std::fixed << std::setprecision(3)
            << query_time_ms << ","
            << prefetch_advise_time_ms << ","
            << query_time_ms + prefetch_advise_time_ms
            << std::endl;

  // Each --t trial must start with an empty accumulator.
  prefetchAdviseTimeMs() = 0.0;
}

template<typename T>
T* loadToGPU(const T* src, int numEntries, cub::CachingDeviceAllocator& g_allocator) {
  T* dest;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&dest, sizeof(T) * numEntries));
  CubDebugExit(cudaMemcpyAsync(dest, src, sizeof(T) * numEntries, cudaMemcpyHostToDevice));
  return dest;

}

template<typename T>
T* loadToManaged(const T* src, int numEntries, cub::CachingDeviceAllocator& g_allocator) {
     T* ptr = nullptr;
    size_t bytes = sizeof(T) * numEntries;

    cudaError_t err = cudaMallocManaged((void**)&ptr, bytes);


    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMallocManaged failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }

    memcpy(ptr, src, bytes);
#if defined(PREF) || defined(COPY)
    // steady_clock measures host-observed latency. The synchronizations below
    // ensure asynchronous prefetch work has completed before the interval ends.
    const auto start = std::chrono::steady_clock::now();
    int device;
    CubDebugExit(cudaGetDevice(&device));
#ifdef PREF
    size_t total_m, free_m;
    CubDebugExit(cudaMemGetInfo(&free_m, &total_m));
    CubDebugExit(cudaMemPrefetchAsync(ptr, bytes > free_m ? free_m : bytes, device, 0));
    CubDebugExit(cudaDeviceSynchronize());
#endif
#ifdef COPY
    CubDebugExit(cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, device));
    CubDebugExit(cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId));
    CubDebugExit(cudaDeviceSynchronize());
#endif
    const auto end = std::chrono::steady_clock::now();
    prefetchAdviseTimeMs() +=
        std::chrono::duration<double, std::milli>(end - start).count();
#endif

    return ptr;
}


#define TILE_SIZE (BLOCK_THREADS * ITEMS_PER_THREAD)

#define CHECK_ERROR() { \
  cudaDeviceSynchronize(); \
  cudaError_t error = cudaGetLastError(); \
  if(error != cudaSuccess) \
  { \
    printf("CUDA error: %s\n", cudaGetErrorString(error)); \
    exit(-1); \
  } \
}

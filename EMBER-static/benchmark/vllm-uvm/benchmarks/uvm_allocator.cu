// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_runtime.h>
#include <sys/types.h>

#include <atomic>
#include <cstdio>

static std::atomic<unsigned long long> allocated_bytes{0};

static void* allocate(ssize_t size, int device, bool managed) {
  int previous;
  if (cudaGetDevice(&previous) != cudaSuccess) return nullptr;
  if (cudaSetDevice(device) != cudaSuccess) return nullptr;
  void* ptr = nullptr;
  cudaError_t error = managed
      ? cudaMallocManaged(&ptr, size, cudaMemAttachGlobal)
      : cudaMalloc(&ptr, size);
  cudaSetDevice(previous);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "UVM experiment allocation: %s\n",
                 cudaGetErrorString(error));
    return nullptr;
  }
  allocated_bytes += size;
  return ptr;
}

extern "C" void* managed_malloc(ssize_t size, int device, cudaStream_t) {
  return allocate(size, device, true);
}

extern "C" void* device_malloc(ssize_t size, int device, cudaStream_t) {
  return allocate(size, device, false);
}

extern "C" void experiment_free(void* ptr, ssize_t, int device, cudaStream_t) {
  int previous;
  if (cudaGetDevice(&previous) != cudaSuccess) return;
  if (cudaSetDevice(device) != cudaSuccess) return;
  cudaError_t error = cudaFree(ptr);
  cudaSetDevice(previous);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "UVM experiment free: %s\n", cudaGetErrorString(error));
  }
}

extern "C" unsigned long long experiment_allocated_bytes() {
  return allocated_bytes.load();
}

extern "C" int experiment_concurrent_managed_access() {
  int device, supported;
  if (cudaGetDevice(&device) != cudaSuccess) return -1;
  if (cudaDeviceGetAttribute(&supported, cudaDevAttrConcurrentManagedAccess,
                           device) != cudaSuccess) return -1;
  return supported;
}

extern "C" int experiment_is_managed(void* ptr) {
  cudaPointerAttributes attributes{};
  if (cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess) return -1;
  return attributes.type == cudaMemoryTypeManaged;
}
